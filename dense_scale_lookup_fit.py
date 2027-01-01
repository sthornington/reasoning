"""Separate the request decision from source selection in a fixed-size final adapter."""

import math
import sys
from pathlib import Path

import dense_joint_compact as joint
import dense_scale_lookup_trace as trace
from binding_portable import checksum
from width_study import read

p, f, j = trace.p, trace.f, trace.j
WIDE, SMALL = trace.SIZES
SCRIPT = Path(__file__)
BASE, RESTORE = "original", "restore"
GATE, SOURCE, BOTH, MEAN, SHIFT, COPY = (
    "lookup",
    "source",
    "both",
    "mean",
    "shift",
    "copy",
)
A, B = joint.LEFT, joint.RIGHT
HIDDEN = 8448
WIDTH = 2816


def arms(size):
    trace.base(size)
    return (GATE, SOURCE, BOTH, MEAN, SHIFT) + ((COPY,) if size == SMALL else ())


def marker(size):
    return trace.marker(size, trace.TRAIN).with_name("adapters.json")


def files(size, name):
    model, adapter = trace.base(size)[2]
    if name in (BASE, RESTORE):
        return model, adapter
    if name not in arms(size):
        raise ValueError("Unknown lookup method")
    return model, marker(size).with_name(name + ".lora.gguf")


def config(size):
    return {
        "script": checksum(SCRIPT),
        "size": size,
        "files": trace.base(size)[1],
        "capture": checksum(trace.SCRIPT),
        "training": [
            read(trace.marker(size, k))["digest"] for k in (trace.TRAIN, trace.SWAP)
        ],
        "write": checksum(Path(f.b.a.__file__)),
        "transfer": read(marker(WIDE))["digest"] if size == SMALL else None,
    }


def targets(logits, swaps):
    import numpy as np

    if logits.shape != (288, 4) or len(swaps) != 96:
        raise ValueError("Expected 24 training quartets")
    ids = np.arange(288)
    active = ids[(ids // 3) % 4 != 3]
    sign = np.where((active // 3) % 4 == 2, -1.0, 1.0)
    source = sign * np.maximum(
        0.0, 3.0 - sign * (logits[active, 0] - logits[active, 1])
    )
    lift = np.maximum(0.0, np.asarray(swaps).reshape(24, 4)[:, :3]).reshape(12, 6)
    if not np.isfinite(lift).all() or lift.sum() <= 0:
        raise ValueError("No positive causal training signal")
    alternatives = np.stack(
        [lift, np.full_like(lift, lift.mean()), np.roll(lift, 1, axis=0)], axis=-1
    )
    gate = np.zeros((len(active), 3))
    gate[1::3] = alternatives.reshape(-1, 3)
    return active, gate, source, np.where(sign > 0, 0.75, 1.5)


def regression(x, guard, gate, source, weights):
    import numpy as np

    z = guard / np.linalg.norm(guard, axis=1, keepdims=True)
    projection = np.linalg.lstsq(z @ z.T, z @ x.T, rcond=1.0e-11)[0]
    design = x - projection.T @ z
    kernel = design @ design.T
    scale = float(np.trace(kernel) / (32 * len(x)))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate guards")

    def fit(y, weight):
        return design.T @ np.linalg.solve(kernel + np.diag(scale / weight), y)

    solution = np.column_stack([fit(gate, np.ones(len(x))), fit(source, weights)])
    if not np.isfinite(solution).all() or np.max(np.abs(guard @ solution)) > 1e-4:
        raise ValueError("Failed to protect the fixed responses")
    return solution


def directions(head, right):
    import numpy as np

    if np.linalg.matrix_rank(right) != 7:
        raise ValueError("Need seven active directions")
    q, r = np.linalg.qr(right)
    cond = float(np.linalg.cond(head @ q))
    if cond >= 50 or np.linalg.matrix_rank(head @ q) != 4:
        raise ValueError("Poorly conditioned source adjustment")
    first = np.array([1.0, 1.0, 0.0, 0.0])
    second = np.array([0.5, -0.5, 0.0, 0.0])
    gate = np.linalg.pinv(head) @ first
    coef = np.linalg.solve(r, np.linalg.pinv(head @ q) @ second)
    if not np.allclose(head @ gate, first) or not np.allclose(
        head @ right @ coef, second
    ):
        raise ValueError("Failed to separate lookup and source")
    return gate, coef, cond


def load(gg, path):
    import numpy as np

    rd = gg.GGUFReader(str(path))
    old = {t.name: t.data.copy() for t in rd.tensors}
    if (
        float(rd.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 2.0
        or old[A].shape != (8, HIDDEN)
        or old[B].shape != (WIDTH, 8)
        or not all(x.dtype == "<f2" and np.isfinite(x).all() for x in old.values())
    ):
        raise ValueError("Different adapter")
    return old


def modify(old, name, solution, gate, coef, donor=None):
    import numpy as np

    a, b = old[A].copy(), old[B].copy()
    if a[-1].any() or b[:, -1].any():
        raise ValueError("No vacant slot")
    if name != GATE:
        a[:7] = a[:7].astype(float) + 4 * np.outer(coef, solution[:, 3])
    if name == COPY:
        a[-1] = donor[A][-1]
        b[:, -1] = donor[B][:, -1]
    elif name != SOURCE:
        index = {GATE: 0, BOTH: 0, MEAN: 1, SHIFT: 2}[name]
        a[-1] = 4 * solution[:, index]
        b[:, -1] = gate
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Overflow in stored factors")
    return {**old, A: a, B: b}


def features(gg, model, size):
    import numpy as np

    rd = gg.GGUFReader(str(model))
    tab = {x.name: x for x in rd.tensors}
    if "output.weight" in tab:
        raise ValueError("Need tied token embedding")
    tok = tab["token_embd.weight"]
    eps = float(rd.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    head = (
        gg.quants.dequantize(tok.data[0, 0, np.asarray(p.GOLD)], tok.tensor_type)
        .reshape(4, -1)
        .astype(float)
    )
    head *= tab["output_norm.weight"].data.reshape(-1)
    train = np.asarray(trace.checked(size, trace.TRAIN))
    raw = np.memmap(
        trace.marker(size, trace.TRAIN).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(len(train) + len(trace.duplicates(len(train))), trace.FULL // 4),
    )
    data = raw[: len(train), 6:].astype(float)
    rms = np.sqrt(np.mean(data[:, HIDDEN:] ** 2, axis=1) + eps)
    x = data[:, :HIDDEN] / rms[:, None]
    if not np.isfinite(x).all() or len(train) != 1488 or not 0 < eps < 0.01:
        raise ValueError("Missing final activations")
    active, gate, source, weights = targets(
        train[:288, :4], trace.checked(size, trace.SWAP)
    )
    guard = np.setdiff1d(np.arange(len(x)), active)
    solution = regression(x[active], x[guard], gate, source, weights)
    return x, active, guard, solution, head, gate[:, 0], source


def response(head, x, tensors):
    return (x @ tensors[A].astype(float).T) @ (head @ tensors[B].astype(float)).T * 0.25


def checked(size, file=None, verify=False):
    doc = j.c.load(file or marker(size), config(size))
    ref = trace.base(size)[1]
    names = set(arms(size))
    if (
        set(doc["refs"]) != names
        or set(doc["scores"]) != names
        or not 1 <= doc["cond"] < 50
    ):
        raise ValueError("Incomplete lookup edit")
    hashes = {ref["adapter"]}
    for name in arms(size):
        info = doc["refs"][name]
        stats = doc["scores"][name]
        if (
            any(info[k] != ref[k] for k in ("model", "parameters", "bytes"))
            or sum(q.stat().st_size for q in files(size, name)) != info["bytes"]
            or info["adapter"] in hashes
            or len(stats) != 5
            or not all(math.isfinite(x) and x >= 0 for x in stats)
        ):
            raise ValueError("Invalid fixed-cost candidate")
        hashes.add(info["adapter"])
        if verify and checksum(files(size, name)[1]) != info["adapter"]:
            raise ValueError("Changed adapter")
    return doc


def deployment(size, name):
    if name in (BASE, RESTORE):
        return trace.base(size)
    return trace.base(size)[0], checked(size)["refs"][name], files(size, name)


def run(size):
    import numpy as np

    import bit_tensors

    path = marker(size)
    if path.exists():
        return checked(size, verify=True)
    cfg = config(size)
    _, ref, paths = trace.base(size)
    verify = f.d.tr.r.t.a.verify
    verify(ref, paths)
    gg = bit_tensors.library()
    x, active, guard, solution, head, gate_target, source_target = features(
        gg, paths[0], size
    )
    original = load(gg, paths[1])
    gate, coef, cond = directions(head, original[B][:, :7].astype(float))
    old = response(head, x, original)
    donor = None
    if size == SMALL:
        checked(WIDE, verify=True)
        donor = load(gg, files(WIDE, GATE)[1])
        if not np.array_equal(donor[A][:7], original[A][:7]) or not np.array_equal(
            donor[B][:, :7], original[B][:, :7]
        ):
            raise ValueError("Different last layer")
    doc = {
        "cond": cond,
        "refs": {},
        "scores": {},
        "positive": int((gate_target > 0).sum()),
    }

    def error(pred, truth):
        return float(np.sum((pred - truth) ** 2) / np.sum(truth**2))

    for name in arms(size):
        modified = modify(original, name, solution, gate, coef, donor)
        dest = files(size, name)[1]
        f.b.a.write(gg, dest, modified)
        saved = load(gg, dest)
        if not joint.j.identical(modified, saved):
            raise ValueError("Round trip failed")
        delta = response(head, x, saved) - old
        y = delta[active]
        diff = y[:, 0] - y[:, 1]
        common = y[:, :2].mean(axis=1)
        metrics = [
            error(common, gate_target),
            error(diff, source_target),
            float(np.max(np.abs(y[:, 2:]))),
            float(np.max(np.abs(delta[guard]))),
            float(np.sqrt(np.mean(delta[guard] ** 2))),
        ]
        doc["scores"][name] = metrics
        doc["refs"][name] = {**ref, "adapter": checksum(dest)}
        print(
            size,
            name,
            "score errors and guard drift",
            *(round(q, 6) for q in metrics),
            flush=True,
        )
    verify(ref, paths)
    j.c.save(path, cfg, doc, lambda file: checked(size, file, True))


def jobs():
    from campaign import Work

    for size in trace.SIZES:
        deps = [trace.marker(size, k) for k in (trace.TRAIN, trace.SWAP)]
        if size == SMALL:
            deps.append(marker(WIDE))
        yield Work(
            "lookup-adapter-" + size,
            marker(size),
            (
                "flock",
                ".local/budget-export.lock",
                "./run-block-cut",
                "--lookup-fit",
                size,
            ),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
