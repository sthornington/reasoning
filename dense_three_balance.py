"""Reprogram the shared layer-13 premise input using the teacher's matched choices."""

import math
import re
from pathlib import Path

import dense_three_format as parent
import dense_three_nuisance as original
from binding_portable import checksum
from width_study import read

x, c, w, m, j = original.x, original.c, original.w, original.m, original.j
trial = parent.trial
ROOT = parent.ROOT / "balance"
SCRIPT = Path(__file__)
READY = ROOT / "fit.json"
BASE, DIRECT, PAIRED, DISTANCE, BOTH, REVERSE, RESET = (
    "base",
    "direct",
    "paired",
    "distance",
    "combined",
    "reverse",
    "restore",
)
EDITS = (DIRECT, PAIRED, DISTANCE, BOTH, REVERSE)
ORDER = (BASE, *EDITS, RESET)
WEIGHT = 64


def teacher_file():
    return x.study().teacher().marker(x.s.TEST)


def config():
    return {
        "driver": checksum(SCRIPT),
        "origin": parent.deployment(parent.PLUS)[1],
        "trace": read(original.trace.marker())["digest"],
        "original": read(original.READY)["digest"],
        "input": read(x.SEAL)["digest"],
        "teacher": read(teacher_file())["digest"],
        "reader": checksum(c.SCRIPT),
        "writer": checksum(Path(w.pair.__file__)),
    }


def supervision(qs, rows):
    import numpy as np

    signed = c.supervision(qs, rows)[:, 0]
    values = []
    for q in qs:
        initial, removed, limit = map(
            int, re.findall(r"(?:held |removed |at least |less than )(\d+)", q.prompt)
        )
        values.append(abs(initial - removed - limit))
    if not np.all(np.isin(values, np.arange(1, 8))):
        raise ValueError("Changed inventory distances")
    return np.column_stack([signed, signed * np.array(values) / 4])


def penalty(n, changes, weight):
    import numpy as np

    if (
        changes.ndim != 2
        or changes.shape[1] != 2
        or weight < 0
        or np.any(changes < 0)
        or np.any(changes >= n)
        or len(np.unique(changes)) != changes.size
    ):
        raise ValueError("Expected disjoint pairs")
    # For one pair D=[-1,1]. (I+w D.T D)^-1 = I - w/(1+2w) D.T D.
    result = np.eye(n)
    a, b = changes.T
    ratio = weight / (1 + 2 * weight)
    result[a, a] -= ratio
    result[b, b] -= ratio
    result[a, b] = result[b, a] = ratio
    return result


def solve(k, residual, groups, changes):
    import numpy as np

    if not np.array_equal(groups[changes[:, 0]], groups[changes[:, 1]]):
        raise ValueError("Pair crosses subject boundary")
    outputs = {}
    held = {}
    for label, coeff in [((DIRECT, DISTANCE), 0), ((PAIRED, BOTH), WEIGHT)]:
        reg = penalty(len(k), changes, coeff)
        pred = np.zeros_like(residual, dtype=float)
        for subject in np.unique(groups):
            test = groups == subject
            keep = ~test
            sub = k[keep][:, keep]
            model = sub + reg[keep][:, keep] * sub.diagonal().mean()
            pred[test] = k[test][:, keep] @ np.linalg.solve(model, residual[keep])
        fit = np.linalg.solve(k + reg * k.diagonal().mean(), residual)
        for i, name in enumerate(label):
            outputs[name] = fit[:, i]
            held[name] = pred[:, i]
    outputs[REVERSE] = -outputs[PAIRED]
    held[REVERSE] = -held[PAIRED]
    return outputs, held


def metrics(pred, qs, noise, changes):
    import numpy as np

    groups = np.array([q.kind.startswith("start") for q in qs])
    x, y = pred[changes].T
    right = (x < 0) & (y > 0)
    which = groups[changes[:, 0]]
    if which.sum() != 96 or len(which) != 192:
        raise ValueError("Unbalanced premises")
    return [
        int(np.sum(pred * np.array([2 * q.side - 1 for q in qs]) > 0)),
        int(np.sum(np.prod(pred[noise], axis=1) < 0)),
        *(
            int(v)
            for mask in (which, ~which)
            for v in (right[mask].sum(), (y[mask] > x[mask]).sum())
        ),
    ]


def train(qs, rows, z, keep, prior):
    import numpy as np

    noise, changes = original.pairs(qs)
    target = supervision(qs, rows)
    groups = np.array([int(q.group.rsplit("-", 1)[1]) for q in qs])
    if sorted(groups) != sorted(list(range(8)) * 60):
        raise ValueError("Incomplete groups")
    q = original.basis(keep)
    design = z - (z @ q) @ q.T
    old = z @ prior
    coeff, held = solve(design @ design.T, target - old[:, None], groups, changes)
    shifts = {key: design.T @ a for key, a in coeff.items()}
    if any(
        not np.isfinite(v).all() or np.max(np.abs(keep @ v)) > 1e-7
        for v in shifts.values()
    ):
        raise ValueError("Training protection failed")
    return shifts, {
        key: metrics(old + held.get(key, 0), qs, noise, changes) for key in ORDER[:-1]
    }


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown contrast")
    return ROOT / (arm + ".lora.gguf")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    _, ref, files, _ = parent.deployment(parent.PLUS)
    if (
        set(doc["cv"]) != set(ORDER[:-1])
        or set(doc["files"]) != set(EDITS)
        or set(doc["errors"]) != set(EDITS)
    ):
        raise ValueError("Missing results")
    if (
        len({r["adapter"] for r in doc["files"].values()} | {ref["adapter"]})
        != len(EDITS) + 1
    ):
        raise ValueError("Indistinct edits")
    for values in doc["cv"].values():
        if any(
            type(v) != int or not 0 <= v <= n
            for v, n in zip(values, [480, 192, 96, 96, 96, 96], strict=True)
        ):
            raise ValueError("Impossible result")
    for arm, item in doc["files"].items():
        errors = doc["errors"][arm]
        if (
            item != {**ref, "adapter": item["adapter"]}
            or path(arm).stat().st_size != files[1].stat().st_size
            or (verify and checksum(path(arm)) != item["adapter"])
            or len(errors) != 3
            or not all(math.isfinite(v) and v >= 0 for v in errors)
        ):
            raise ValueError("Invalid deployment")
    return doc


def deployment(arm):
    if arm not in ORDER:
        raise ValueError("Unknown deployment")
    n, ref, files, v = parent.deployment(parent.PLUS)
    if arm in EDITS:
        ref = checked()["files"][arm]
        files = files[0], path(arm)
    return n, ref, files, v


def fit():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    n, ref, files, _ = deployment(BASE)
    verify = c.tr.r.t.a.verify
    verify(ref, files)
    if n != 7:
        raise ValueError("Expected seven deletions")
    states = m.capture.states(m.MODEL)[0]
    prior = c.fits(states)[c.BOTH]
    keep = m.reader.normalize(states[:, c.SITE])
    z = m.reader.normalize(original.trace.states()[:, c.SITE])
    qs = x.questions()
    rows = x.study().teacher().checked(x.s.TEST)["rows"]
    shifts, cv = train(qs, rows, z, keep, prior[:, 0])
    print("Verified paired training", cv, flush=True)
    gg = bit_tensors.library()

    def tensors(file):
        return {
            item.name: item.data.copy() for item in gg.GGUFReader(str(file)).tensors
        }

    base = tensors(files[1])
    full = tensors(c.deployment(c.BOTH)[2][1])
    for name in (w.U, w.G, w.D):
        for suffix in (w.A, w.B):
            if not np.array_equal(base[name + suffix], full[name + suffix]):
                raise ValueError("Different layer 13 reader")
    scale = np.sqrt(w.W) * next(
        t for t in gg.GGUFReader(str(files[0])).tensors if t.name == w.N
    ).data.reshape(-1).astype(float)
    idx = w.checked()["picked"]
    files_out = {}
    errors = {}
    for arm, delta in shifts.items():
        target = prior.copy()
        target[:, 0] += delta
        updated = c.update(base, prior, target, scale, idx)
        out = path(arm)
        w.pair.write(gg, out, updated)
        stored = tensors(out)
        changed = w.U + w.A
        if set(stored) != set(base) or {
            k for k, v in base.items() if not np.array_equal(stored[k], v)
        } != {changed}:
            raise ValueError("Changed another tensor")
        actual = (
            (stored[changed].astype(float) - base[changed].astype(float)) * scale / 2
        )
        relative = np.max(np.linalg.norm(actual - delta, axis=1)) / np.linalg.norm(
            delta
        )
        drift = np.max(np.abs(keep @ actual.T))
        if relative > 0.01 or drift > 0.02:
            raise ValueError(f"Unexpected rounding {relative}, {drift}")
        errors[arm] = [
            float(np.linalg.norm(delta) / np.linalg.norm(prior[:, 0])),
            float(relative),
            float(drift),
        ]
        files_out[arm] = {**ref, "adapter": checksum(out)}
    verify(ref, files)
    j.c.save(
        READY,
        cfg,
        {"files": files_out, "cv": cv, "errors": errors},
        lambda file: checked(file, True),
    )
    print("Verified shared premise update", errors, flush=True)


def job():
    from campaign import Work

    return Work(
        "balance-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-balance"),
        (teacher_file(), original.READY, parent.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
