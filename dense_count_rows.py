"""Fit four simultaneous count errors and write a gated least-squares choice in layer 25."""

import itertools
import math
import sys
from pathlib import Path

import dense_count_cross as study
from binding_portable import checksum
from rule_vote_rank import save_adapter
from width_study import read

p, c = study.prior, study.c
x, t = p.x, p.t
WIDTH, HIDDEN = 2816, 8448
COUNT, DIRECT, CYCLE, SILENT = MODES = ("count", "answer", "cycle", "cut")
N = 12
PREFIX = "blk.25.ffn_"
GATE, UP, DOWN = [PREFIX + key + ".weight" for key in ("gate", "up", "down")]
RIDGE = 0.025


def marker(a):
    if a not in study.PARENTS:
        raise ValueError("Unknown deployment")
    return study.ROOT / a / "learned.json"


def path(a, m):
    if m not in MODES:
        raise ValueError("Unknown comparison")
    return marker(a).with_name(m + ".gguf")


def tap(a):
    return t.path.marker(t.CONTROL, t.b.STATE) if a == p.REPAIR else t.tap(a)


def config(a):
    return {
        "code": checksum(Path(__file__)),
        "panel": read(study.READY)["digest"],
        "cases": study.config()["questions"],
        "source": p.deployment(a)[0],
        "logic": read(p.marker(a))["digest"],
        "guard": read(tap(a))["digest"],
        "writer": checksum(Path("rule_vote_rank.py")),
    }


def rms(z):
    import numpy as np

    return np.sqrt(np.mean(z * z, axis=1, keepdims=True) + 1e-5)


def silu(z):
    import numpy as np

    return z / (1 + np.exp(-np.clip(z, -80, 80)))


def ridge(x, y):
    import numpy as np

    gram = x @ x.T
    rate = RIDGE * np.var(x, axis=0).sum()
    if not rate > 0 or len(x) != len(y):
        raise ValueError("Degenerate screen")
    gram.flat[:: len(x) + 1] += rate
    return np.linalg.solve(gram, y).T @ x


def labels():
    import numpy as np

    errors = np.array([v for _, (_, _, v) in x.puzzles()], float) - 1
    answers = (errors == 0).astype(float) - 0.25
    if not np.all(np.sum(errors == 0, axis=1) == 1):
        raise ValueError("Ambiguous")
    return errors, answers


def measure(scores, y):
    import numpy as np

    right = np.logical_and(
        (scores.argmax(1) == y.argmax(1)),
        (scores == scores.max(1, keepdims=True)).sum(1) == 1,
    )
    return [int(right.reshape(-1, size).all(1).sum()) for size in (1, 2, 8)]


def probe(z):
    import numpy as np

    counts, y = labels()
    odd = [
        sum(a[i] > a[j] for i in range(4) for j in range(i + 1, 4)) % 2
        for a in itertools.permutations(x.LETTERS)
    ]
    folds = {
        "permutation": np.tile(np.repeat(odd, 8).astype(bool), 2),
        "order": np.arange(384) < 192,
    }
    out = {}
    for key, mask in folds.items():
        if mask.sum() != 192 or not (mask.reshape(-1, 8).sum(1) % 8 == 0).all():
            raise ValueError("Leaked a pair")
        truth = np.hstack((counts, y))
        scores = np.zeros_like(truth)
        for select in (mask, ~mask):
            scores[~select] = z[~select] @ ridge(z[select], truth[select]).T
        out[key] = [measure(-(scores[:, :4] ** 2), y), measure(scores[:, 4:], y)]
    return out


def calibration(a):
    import numpy as np

    p.checked(a, verify=True)
    if a == p.REPAIR:
        t.path.checked(t.CONTROL, t.b.STATE)
    else:
        t.recorder().checked(t.CONTROL, a)
    raw = np.memmap(
        p.marker(a).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(p.N + len(p.REPLAYS), p.stride(a) // 4),
    )
    aux = np.memmap(
        tap(a).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(768, t.path.STRIDE // 4),
    )
    z = np.vstack(
        [raw[:384, 50 * WIDTH : 51 * WIDTH], aux[:512, 50 * WIDTH : 51 * WIDTH]]
    ).astype(float)
    end = raw[:384, 51 * WIDTH : 52 * WIDTH].astype(float)
    return z / rms(z), end


def base_weights(gg, a):
    import numpy as np

    _, (model, adapter) = p.deployment(a, verify=True)
    q = gg.GGUFReader(str(model))
    tensors = {v.name: v for v in q.tensors}
    reader = gg.GGUFReader(str(adapter))
    if float(reader.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8:
        raise ValueError("Unknown scale")
    old = {v.name: v.data.copy() for v in reader.tensors}

    def gain(key):
        u = tensors[key].data.reshape(-1).astype(float)
        if u.shape != (WIDTH,) or not np.isfinite(u).all() or np.min(abs(u)) < 1.0e-6:
            raise ValueError("Wrong normalization")
        return u

    gains = gain(PREFIX + "norm.weight")
    word = tensors["token_embd.weight"]
    if "output.weight" in tensors:
        raise ValueError("Untied readout")
    w = gg.dequantize(
        word.data.reshape(131072, -1)[list(x.CODES)], word.tensor_type
    ).astype(float) * gain("output_norm.weight")
    matrices = {}
    for name, dim in [(GATE, WIDTH), (UP, WIDTH), (DOWN, HIDDEN)]:
        z = tensors[name]
        if int(z.tensor_type) != 11 or z.shape[0] != dim:
            raise ValueError("Unexpected projection")
        matrices[name] = gg.dequantize(z.data, z.tensor_type).reshape(-1, dim)
    return gains, w, matrices, old


def original(mats, old, name):
    import numpy as np

    v = mats[name].copy()
    a = old.get(name + ".lora_a")
    if a is not None:
        b = old[name + ".lora_b"]
        v += np.float32(8 / len(a)) * (b.astype("f") @ a.astype("f"))
    return v


def select(activity, down):
    import numpy as np

    energy = np.mean(activity**2, axis=0) * (down**2).sum(0)
    if len(energy) != HIDDEN or not np.isfinite(energy).all():
        raise ValueError("Bad activation energy")
    chosen = []
    for j in np.argsort(energy, kind="stable"):
        if all(i // 256 != j // 256 for i in chosen):
            chosen.append(int(j))
        if len(chosen) == N:
            return chosen
    raise ValueError("No available slots")


def design(z, end, gain, letters, acts, directions):
    import numpy as np

    errors, y = labels()
    lead = z[:384]
    # Remove original selected contributions, then compensate the remaining letter scores.
    before = (end - acts[:384] @ directions.T) @ letters.T
    norm = float(np.median(rms(end)))
    target = (before.mean(1, keepdims=True) - before) / norm
    reg = ridge(lead, np.hstack((errors, y, target)))
    count, answer, bias = np.split(reg, 3)
    indicator = ridge(z, np.where(np.arange(len(z))[:, None] < 384, 6.0, -10.0))[0]
    common = np.tile(indicator, (4, 1))
    dual = letters.T @ np.linalg.inv(letters @ letters.T)
    dual -= dual.mean(1, keepdims=True)
    if not np.allclose(letters @ dual, np.eye(4) - 0.25, atol=1e-8):
        raise ValueError("Cannot separate letter preferences")
    designs = {}
    for m in MODES:
        if m == DIRECT:
            gate = np.vstack([common] * 3)
            up = np.vstack([answer, answer, bias])
            W = 3 * dual / silu(6.0)
        else:
            gate = np.vstack([common + count, common - count, common])
            up = np.vstack([count, count, bias])
            W = -3 * (np.roll(dual, 1, axis=1) if m == CYCLE else dual)
        down = norm * np.hstack([W, W if m == DIRECT else -W, dual / silu(6.0)])
        if m == SILENT:
            down *= 0
        designs[m] = (gate / gain, up / gain, down)
    return designs


def edit(name, base, old, indices, desired):
    import numpy as np

    # Existing columns keep exactly their previous scale. Unused rows pad the rank
    # to a power-of-two multiple of the original so FP16 rescaling is exact.
    akey, bkey = name + ".lora_a", name + ".lora_b"
    m, n = base.shape
    k = len(indices)
    r = len(old[akey]) if akey in old else 0
    size = k if not r else r
    while size < r + k:
        size *= 2
    A = np.zeros((size, n), dtype=float)
    B = np.zeros((m, size), dtype=float)
    if r:
        A[:r] = old[akey]
        B[:, :r] = old[bkey] * (size / r)
    where = np.arange(r, r + k)
    if name == DOWN:
        A[:r, indices] = 0
        A[where, indices] = 1
        B[:, where] = (desired - base[:, indices]) * (size / 8)
    else:
        B[indices, :r] = 0
        A[where] = desired - base[indices]
        B[indices, where] = size / 8
    values = {akey: A.astype("<f2"), bkey: B.astype("<f2")}
    if not all(np.isfinite(z).all() for z in values.values()):
        raise ValueError("Nonfinite adapter")
    return values


def verify_delta(base, old, new, name, idx, desired):
    import numpy as np

    v = original(base, new, name)
    first = original(base, old, name)
    a, b = (v.T, first.T) if name == DOWN else (v, first)
    outside = np.ones(len(a), bool)
    outside[idx] = False
    # Dot products can be reduced in different orders at different LoRA ranks.
    if not np.allclose(a[outside], b[outside], rtol=1e-5, atol=1e-7):
        raise ValueError("Changed unrelated rows")
    actual = v[:, idx] if name == DOWN else v[idx]
    diff = float(abs(actual - desired).max())
    if diff > 0.001 * max(1.0, float(abs(desired).max())):
        raise ValueError("Stored edit drift")
    return diff


def checked(a, file=None, verify=False):
    data = c.load(file or marker(a), config(a))
    if (
        len(data["slots"]) != N
        or len({j // 256 for j in data["slots"]}) != N
        or set(data["saved"]) != set(MODES)
    ):
        raise ValueError("Wrong edit")
    for m, record in data["saved"].items():
        if (
            path(a, m).stat().st_size != record["adapter"]
            or not math.isfinite(record["drift"])
            or record["parameters"] <= 0
            or (verify and checksum(path(a, m)) != record["hash"])
        ):
            raise ValueError("Changed saved intervention")
    return data


def run(a):
    import bit_tensors

    if marker(a).exists():
        return checked(a, verify=True)
    marker(a).parent.mkdir(parents=True, exist_ok=True)
    cfg = config(a)
    gg = bit_tensors.library()
    z, end = calibration(a)
    split = probe(z[:384])
    print("Count and direct development checks", a, split, flush=True)
    gain, w, base, old = base_weights(gg, a)
    inp = (z * gain).astype("f")
    acts = silu(inp @ original(base, old, GATE).T) * (inp @ original(base, old, UP).T)
    out = original(base, old, DOWN)
    slots = select(acts, out)
    versions = design(z, end, gain, w, acts[:, slots], out[:, slots])
    saved = {}
    for m, ws in versions.items():
        matrices = old.copy()
        for name, desired in zip((GATE, UP, DOWN), ws, strict=True):
            matrices.update(edit(name, base[name], old, slots, desired))
        dest = path(a, m)
        save_adapter(gg, dest, matrices, len(matrices))
        loaded = {r.name: r.data for r in gg.GGUFReader(str(dest)).tensors}
        diff = max(
            verify_delta(base, old, loaded, name, slots, desired)
            for name, desired in zip((GATE, UP, DOWN), ws, strict=True)
        )
        added = sum(v.size for v in loaded.values()) - sum(v.size for v in old.values())
        saved[m] = {
            "adapter": dest.stat().st_size,
            "hash": checksum(dest),
            "drift": diff,
            "parameters": int(added),
        }
        print(
            a,
            m,
            "adapter",
            dest.stat().st_size,
            "added",
            added,
            "error",
            diff,
            flush=True,
        )
    p.deployment(a, verify=True)
    c.save(
        marker(a),
        cfg,
        {"slots": slots, "saved": saved, "screen": split},
        lambda f: checked(a, f, verify=True),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
