"""Compare independent and joint output damage of physically removable Q3_K groups."""

import math
import struct
from itertools import combinations
from pathlib import Path

import dense_three_donor_guard as guard
import dense_three_sketch_capture as cap
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = cap.ROOT / "groups"
READY = ROOT / "damage.json"
local = cap.local
w = local.prior.w
GROUP = 256
N = local.H // GROUP
COUNTS = (4, 8, 12)
SOURCES = ("problems", "changes", "commands")
ARMS = ("individual", "joint", "worst")
commands = guard.commands.t.f.gate.tr.commands


def config():
    return {
        "driver": checksum(SCRIPT),
        "layer": 13,
        "group": GROUP,
        "counts": list(COUNTS),
        "states": [
            read(p)["digest"] for p in [cap.READY, guard.READY, commands.p.READY]
        ],
        "files": local.config()["parents"][0],
        "scripts": [
            checksum(Path(m.__file__))
            for m in (local, cap, guard, commands, local.prior)
        ],
        "head": local.config()["head"],
    }


def masks(qs):
    import numpy as np

    problems = np.array([int(q.group.split("-")[-1]) % 4 == 2 for q in qs])
    offsets = commands.offsets(commands.p.checked())
    names = [i // 32 for i in range(768)] + [q[0] for q in offsets if q[3]]
    ids = np.array([i for i in names if i < 12])
    held = ids >= 8
    if problems.sum() != 288 or len(held) != guard.N or held.sum() != 376:
        raise ValueError("Unexpected calibration split")
    return problems, held


def gram(y):
    import numpy as np

    flat = np.ascontiguousarray(y.reshape(len(y), -1), dtype=np.float32)
    g = (flat @ flat.T).astype(float)
    if not np.isfinite(g).all() or g.sum() <= 0:
        raise ValueError("Missing output variation")
    return (g + g.T) / (2 * g.sum())


def matrices(parts, qs, split):
    import numpy as np

    flags, held = split
    count = len(qs)
    if parts.shape != (N, count + guard.N, local.W):
        raise ValueError("Wrong grouped output")

    def measure(test):
        cho = np.flatnonzero(flags == test)
        cmd = np.flatnonzero(held == test) + count
        basis = local.prior.contrasts([qs[i] for i in cho]).astype(np.float32)
        # Each contrast changes one piece of evidence, averaging rules and codes.
        movements = np.stack([basis @ piece[cho] for piece in parts])
        return np.stack([gram(parts[:, cho]), gram(movements), gram(parts[:, cmd])])

    return measure(False), measure(True)


def ranking(train, protected, k):
    import numpy as np

    size = train.shape[1]
    valid = sorted(set(range(size)) - set(protected))
    if (
        train.shape != (3, size, size)
        or not 0 < k <= len(valid)
        or not np.isfinite(train).all()
    ):
        raise ValueError("Unexpected group budget")
    comb = list(combinations(valid, k))
    m = np.zeros((len(comb), size))
    m[np.arange(len(comb))[:, None], np.asarray(comb)] = 1
    err = np.array([np.sum((m @ c) * m, axis=1) for c in train])
    if np.min(err) < -1.0e-5:
        raise ValueError("Invalid energy")
    scores = (m @ np.diag(train.mean(0)), err.mean(0), err.max(0))
    return {
        a: list(comb[int(np.argmin(score))])
        for a, score in zip(ARMS, scores, strict=True)
    }


def damage(g, subset):
    import numpy as np

    m = np.zeros(g.shape[1])
    m[subset] = 1
    return [float(np.sqrt(max(0, m @ a @ m))) for a in g]


def observed(rec):
    import numpy as np

    x = np.fromfile(rec.checked(), dtype="<f4", count=rec.N * (local.W + 12)).reshape(
        rec.N, -1
    )
    if not np.isfinite(x).all():
        raise ValueError("Incorrect trace")
    return x


def contributions():
    import numpy as np

    import bit_tensors

    local.checked()
    calc = observed(cap.stage())
    prefixes = observed(guard.recorder())
    qs = cap.data.questions(cap.data.TRAIN)
    selection = masks(qs)
    if (
        read(guard.READY)["config"]["model"]["file"]
        != read(cap.earlier.READY)["config"]["model"]["file"]
    ):
        raise ValueError("Tool input source changed")
    x = np.vstack([calc[:, : local.W], prefixes[:, : local.W]])
    head = local.cut.head(local.cut.FULL)
    idx = list(struct.unpack_from("<4i", head.read_bytes()))
    protected = sorted({i // GROUP for i in idx})
    if len(protected) != 4:
        raise ValueError("Wrong protected groups")
    model = local.cut.MODEL
    adapter = local.prior.tx.fit.path(local.prior.BASE)
    local.cut.depth.tr.r.t.a.verify(config()["files"], (model, adapter))
    gg = bit_tensors.library()
    base = {k.name: k for k in gg.GGUFReader(str(model)).tensors}
    rd = gg.GGUFReader(str(adapter))
    if int(rd.fields["adapter.lora.alpha"].contents()) != 2:
        raise ValueError("Wrong scaling")
    saved = {a.name: a.data.astype(np.float32) for a in rd.tensors}
    total = sum(
        a.n_bytes
        for k, a in base.items()
        if k.endswith(("ffn_up.weight", "ffn_gate.weight", "ffn_down.weight"))
    )
    width_bytes = sum(base[k].n_bytes for k in (w.U, w.G, w.D))

    def matrix(key):
        a = base[key]
        if a.tensor_type.name != "Q3_K":
            raise ValueError("Changed packing")
        v = gg.quants.dequantize(
            a.data.reshape(int(a.shape[1]), -1), a.tensor_type
        ).astype(np.float32)
        lo, hi = saved[key + w.A], saved[key + w.B]
        if lo.shape[0] != hi.shape[1] or v.shape != (hi.shape[0], lo.shape[1]):
            raise ValueError("Unexpected adapter shape")
        v += np.float32(2 / lo.shape[0]) * (hi @ lo)
        return v

    g = x @ matrix(w.G).T
    u = x @ matrix(w.U).T
    hidden = g * np.exp(-np.logaddexp(0.0, -g)) * u
    down = matrix(w.D)
    if down.shape != (local.W, local.H) or not np.isfinite(hidden).all():
        raise ValueError("Wrong response shape")
    observed_four = calc[:, -4:]
    simulated = hidden[: len(calc), idx]
    drift = float(
        np.linalg.norm(observed_four - simulated) / np.linalg.norm(observed_four)
    )
    # Anchor the four available channels to the exact recorded products on reasoning examples.
    hidden[: len(calc), idx] = observed_four
    parts = np.empty((N, len(x), local.W), dtype=np.float32)
    for j in range(N):
        section = slice(j * GROUP, (j + 1) * GROUP)
        parts[j] = hidden[:, section] @ down[:, section].T
    if not np.allclose(
        parts.sum(0)[:10], hidden[:10] @ down.T, atol=0.0001, rtol=0.0001
    ):
        raise ValueError("Grouped response does not reconstruct dense layer")
    local.cut.depth.tr.r.t.a.verify(config()["files"], (model, adapter))
    return (
        matrices(parts, qs, selection),
        protected,
        drift,
        int(total),
        int(width_bytes),
    )


def checked(file=READY):
    doc = local.STORE.load(file, config())
    frozen = doc["protected"]
    if (
        len(set(frozen)) != 4
        or any(i not in range(N) for i in frozen)
        or not 0 <= doc["drift"] < math.inf
        or not 0 < doc["layer"] < doc["ffn"] < config()["files"]["bytes"]
        or set(doc["plans"]) != {str(k) for k in COUNTS}
    ):
        raise ValueError("Changed layer or budget")
    for k in COUNTS:
        rows = doc["plans"][str(k)]
        if set(rows) != set(ARMS):
            raise ValueError("Incomplete selection")
        for ids, train, held in rows.values():
            if (
                len(set(ids)) != k
                or len(ids) != k
                or set(ids) & set(frozen)
                or any(i not in range(N) for i in ids)
                or len(train) != 3
                or len(held) != 3
                or any(not 0 <= v < math.inf for v in train + held)
            ):
                raise ValueError("Invalid group selection")
    return doc


def run():
    if READY.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    (train, held), protected, drift, total, layer = contributions()
    plans = {}
    print(
        "Layer bytes",
        layer,
        "FFN",
        total,
        "four-channel product error",
        drift,
        flush=True,
    )
    for k in COUNTS:
        plans[str(k)] = {
            a: [ids, damage(train, ids), damage(held, ids)]
            for a, ids in ranking(train, protected, k).items()
        }
        print("Screen", k, plans[str(k)], flush=True)
    local.STORE.save(
        READY,
        cfg,
        {
            "protected": protected,
            "drift": drift,
            "ffn": total,
            "layer": layer,
            "plans": plans,
        },
        checked,
    )


def job():
    from campaign import Work

    return Work(
        "sketch-group-screen",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--group-screen"),
        (cap.READY, local.READY, guard.READY, commands.p.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
