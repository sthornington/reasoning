"""Distill the effect of a wider model's date intervention in two spare directions."""

import sys
from pathlib import Path

import dense_evidence_interaction as effect
from binding_portable import checksum
from width_study import read

ev, fit, c = effect.ev, effect.fit, effect.c
cap = ev.cap
WIDE = cap.WIDE
FILES = ev.FILES[:2]
ORDINARY, CLAMP, CONTROL, SWAP = ARMS = ("ordinary", "negative", "matched", "swapped")
N = ev.cases.HALF
SLOTS = slice(30, 32)
ROOT = ev.cases.ROOT / "date-transfer"


def marker(k):
    if k not in FILES:
        raise ValueError("Expected a narrower recipient")
    return ROOT / k / "fitted.json"


def adapter(k, arm):
    if arm not in ARMS:
        raise ValueError("Unknown edit")
    return marker(k).with_name(arm + ".gguf")


def config(k):
    return {
        "driver": checksum(Path(__file__)),
        "captures": [
            [effect.config(key), read(effect.marker(key))["digest"]]
            for key in (WIDE, k)
        ],
        "guard": read(cap.stage(k).marker(k))["digest"],
        "writer": checksum(Path("rule_vote_rank.py")),
    }


def contrasts(logits):
    if logits.shape[-1] != 4:
        raise ValueError("Expected four command scores")
    return logits[..., 2:] - logits[..., :2].mean(axis=-1, keepdims=True)


def dual(head):
    import numpy as np

    if head.ndim != 2 or head.shape[0] != 4 or not np.isfinite(head).all():
        raise ValueError("Unexpected readout")
    goals = np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=float) - 0.25
    w = head.T @ np.linalg.solve(head @ head.T, goals)
    if not np.allclose(head @ w, goals, rtol=0, atol=1e-9):
        raise ValueError("Cannot separate output directions")
    return w


def ingest(k):
    import numpy as np

    import bit_tensors

    source = ev.capture(k).stage(k)
    raw = ev.checked(k)
    info, (model, file) = source.prior.pack.verify(k)
    gg = bit_tensors.library()
    q = gg.GGUFReader(str(model))
    eps = float(q.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    base = {t.name: t for t in q.tensors}
    if (
        "output.weight" in base
        or checksum(file) != info["adapter"]
        or checksum(model) != info["model"]
    ):
        raise ValueError("Different student")
    width = info["widths"][-1]
    a = gg.GGUFReader(str(file))
    mats = {t.name: t.data for t in a.tensors}
    if float(a.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8 or len(mats) != 32:
        raise ValueError("Unexpected source")
    t = base["token_embd.weight"]
    ids = [ev.YES, ev.NO, ev.FACT, ev.WEB]
    head = gg.dequantize(t.data.reshape(131072, -1)[ids], t.tensor_type).astype(float)
    head *= base["output_norm.weight"].data.ravel()
    states = np.fromfile(
        source.trace(k), dtype="<f4", count=N * (width + fit.DIM)
    ).reshape(N, -1)
    z = states[:, :width].astype(float)
    r = states[:, width:].astype(float)
    scores = effect.logits(r[:, None, :], head, eps)[:, 0, :]
    native = np.asarray(raw["records"][:N], dtype=float)[:, [8, 9, 12, 13]]
    if np.sqrt(np.mean((scores - native) ** 2)) >= 0.25:
        raise ValueError("Unexpected baseline mismatch")
    return gg, info, z, r, head, eps, base, mats


def targets(z, r, w, head, eps, selected):
    import numpy as np

    if len(z) != N or len(r) != N:
        raise ValueError("Only training examples are allowed")
    ids = np.array(
        [[i + j for j in range(4)] for i in range(16, N, 32)]
        + [[i + j for j in range(4)] for i in range(24, N, 32)]
    )
    result = {ORDINARY: contrasts(effect.logits(r[:, None, :], head, eps)[:, 0, :])}
    for arm, group in ((CLAMP, effect.MINUS), (CONTROL, effect.MATCH)):
        changes = effect.patch(z[ids], r[ids], w, selected[group], True)
        v = result[ORDINARY].copy()
        v[ids] = contrasts(effect.logits(changes, head, eps))
        result[arm] = v
    v = result[CLAMP].copy()
    v[ids] = v[ids[:, [1, 0, 3, 2]]]
    result[SWAP] = v
    return result


def teacher():
    files = effect.checked(WIDE)
    gg, _, z, r, head, eps, base, mats = ingest(WIDE)
    w = fit.unpack(gg, base["blk.25.ffn_down.weight"]).astype(float)
    a, b = (mats[v].astype(float) for v in (fit.prior.A, fit.prior.B))
    if len(a) != 32:
        raise ValueError("Wrong source rank")
    w += (b @ a) * 0.25
    return targets(z, r, w, head, eps, files["selected"])


def directions(z, r, head, eps, guard, goals):
    import numpy as np

    den = np.sqrt(np.mean(r**2, axis=1, keepdims=True) + eps)
    diff = (goals - contrasts(effect.logits(r[:, None, :], head, eps)[:, 0, :])) * den
    design = np.vstack([z, guard])
    desired = np.vstack([diff, np.zeros((len(guard), 2))])
    a = fit.ridge(design, desired)
    b = dual(head) * 4
    size = np.sqrt(np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=0))
    left = np.ascontiguousarray(a / size[:, None], dtype="<f2")
    right = np.ascontiguousarray(b * size[None, :], dtype="<f2")
    if (
        not np.isfinite(left).all()
        or not np.isfinite(right).all()
        or min(np.linalg.norm(v) for v in (left, right)) <= 0
    ):
        raise ValueError("Empty correction")
    return left, right


def combine(mats, left, right):
    import numpy as np

    a, b = (mats[v].copy() for v in (fit.prior.A, fit.prior.B))
    if (
        len(a) != 32
        or b.shape[1] != 32
        or np.any(a[SLOTS])
        or np.any(b[:, SLOTS])
        or left.shape != a[SLOTS].shape
        or right.shape != b[:, SLOTS].shape
    ):
        raise ValueError("Requested adapter directions are in use")
    a[SLOTS], b[:, SLOTS] = left, right
    return {**mats, fit.prior.A: a, fit.prior.B: b}


def checked(k, file=None):
    d = c.load(file or marker(k), config(k))
    if set(d) != set(ARMS) or len({m["adapter"] for m in d.values()}) != len(ARMS):
        raise ValueError("Missing or identical interventions")
    ref = read(ev.capture(k).stage(k).marker(k))["config"]
    for arm, m in d.items():
        if checksum(adapter(k, arm)) != m["adapter"] or any(
            m[key] != ref[key] for key in ("parameters", "bytes", "model")
        ):
            raise ValueError("Size or weights changed")
    return d


def run(k):
    import numpy as np

    from rule_vote_rank import save_adapter

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    goals = teacher()
    effect.checked(k)
    gg, info, z, r, head, eps, _, mats = ingest(k)
    cap.check(k)
    stable = cap.stage(k)
    spec = read(stable.marker(k))["config"]
    if any(spec[q] != info[q] for q in ("adapter", "model")):
        raise ValueError("Guard features for different model")
    raw = np.fromfile(stable.trace(k), dtype="<f4").reshape(cap.N, -1)
    guard = raw[
        cap.PRIMARY + 4 * cap.TRAIN : cap.N - len(cap.REPLAY), : z.shape[1]
    ].astype(float)
    if guard.shape != (96, z.shape[1]):
        raise ValueError("Wrong guard count")
    model, _ = ev.capture(k).stage(k).prior.pack.verify(k)[1]
    marker(k).parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for arm, y in goals.items():
        left, right = directions(z, r, head, eps, guard, y)
        dest = adapter(k, arm)
        save_adapter(gg, dest, combine(mats, left, right), len(mats))
        results[arm] = {
            "model": info["model"],
            "adapter": checksum(dest),
            "parameters": info["parameters"],
            "bytes": model.stat().st_size + dest.stat().st_size,
        }
    c.save(marker(k), cfg, results, lambda f: checked(k, f))
    print(
        "Verified two-direction date transfer", k, results[CLAMP]["bytes"], flush=True
    )


def jobs():
    from campaign import Work

    yield from effect.jobs()
    for k in FILES:
        yield Work(
            "month-transfer-" + k,
            marker(k),
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--month-transfer",
                k,
            ),
            (effect.marker(k), effect.marker(WIDE), cap.stage(k).marker(k)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
