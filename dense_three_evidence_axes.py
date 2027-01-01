"""Select evidence readouts by training split and replicate them across widths."""

import math
import sys
from pathlib import Path

import dense_three_evidence_depth as depth
import dense_three_order_teacher as coach
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = depth.ROOT / "axes"
RIDGE = 0.1
CUTS = depth.CUTS
SITES = range(depth.LAYERS + 1)
FACTORS = ("Card", "Date", "Digit")
LABEL, TEACHER, CONTROL = METHODS = ("labels", "teacher", "rotated")
STORE = coach.STORE


def marker(c):
    if c not in CUTS:
        raise ValueError("Unknown cut")
    return ROOT / (c + ".json")


def path(c, m):
    if m not in METHODS:
        raise ValueError("Unknown supervision")
    return marker(c).with_suffix("." + m + ".f32")


def config(c):
    return {
        "program": checksum(SCRIPT),
        "reader": checksum(depth.SCRIPT),
        "input": read(depth.marker(c))["digest"],
        "cut": c,
        "teacher": read(coach.SOFT)["digest"],
        "ridge": RIDGE,
        "lock": None if c == CUTS[0] else read(marker(CUTS[0]))["digest"],
    }


def split():
    import numpy as np

    group = np.arange(depth.TRAIN) // 8
    k, i = group // 12, group % 12
    return np.where((k < 12) & (i < 8))[0], np.where((k >= 12) & (i >= 8))[0]


def signs(n):
    import numpy as np

    if n % 8 or n == 0:
        raise ValueError("Expected whole factorial groups")
    return np.where(np.arange(n)[:, None] & np.array([4, 2, 1]), 1.0, -1.0)


def targets(logs):
    import numpy as np

    if logs.ndim != 2 or logs.shape[1] != 4 or not np.isfinite(logs).all():
        raise ValueError("Invalid teacher scores")
    y = signs(len(logs))
    score = logs.reshape(-1, 8, 4)
    ans = np.logaddexp(score[:, :, 2], score[:, :, 3])
    catalog = np.logaddexp(score[:, :, 1], ans) - score[:, :, 0]
    date = ans - score[:, :, 1]
    card = catalog[:, 4:] - catalog[:, :4]
    same = date[:, 6:] - date[:, 4:6]
    # Magnitudes are paired within a group and repeated across the relevant bit.
    energy = np.stack((np.tile(card, (1, 2)), np.tile(same, (1, 4))), axis=2)
    scale = np.sqrt(np.mean(energy**2, axis=(0, 1)))
    if np.min(scale) < 1e-10 or not np.isfinite(scale).all():
        raise ValueError("No informative contrasts")

    def weight(z):
        return y[:, :2] * (z / scale).reshape(-1, 2)

    return np.column_stack((y, weight(energy), weight(np.roll(energy, 1, axis=0))))


def estimate(x, y):
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(y) == 0:
        raise ValueError("Unmatched training data")
    location = x.mean(axis=0)
    delta = x - location
    gram = delta @ delta.T
    gram.flat[:: len(gram) + 1] += RIDGE
    offset = y.mean(axis=0)
    w = delta.T @ cho_solve(cho_factor(gram, overwrite_a=True), y - offset)
    b = offset - location @ w
    rows = np.column_stack((w.T, b)).astype("<f4")
    if not np.isfinite(rows).all():
        raise ValueError("Bad readout")
    return rows


def project(x, rows):
    return (x @ rows[:, :-1].T) + rows[:, -1]


def metric(scores, k):
    import numpy as np

    expected = signs(len(scores))[:, k] > 0
    correct = (scores > 0) == expected
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid predictions")
    return [
        int(correct.sum()),
        int((scores[expected] > scores[~expected]).sum()),
        int((correct[expected] & correct[~expected]).sum()),
    ]


def metrics(scores):
    return [metric(scores[:, j], j) for j in range(3)]


def choose(valid):
    if len(valid) != len(SITES):
        raise ValueError("Incomplete block selection")

    def rank(j, k):
        hits, _, both = valid[j][k]
        return (hits, both, -j)

    return [max(SITES, key=lambda i, k=k: rank(i, k)) for k in (0, 1)]


def actions(pred):
    import numpy as np

    y = signs(len(pred))
    labels = np.where(y[:, 0] < 0, 0, 1 + (y[:, 1] > 0))

    def decide(card, date):
        return np.where(card > 0, 1 + (date > 0), 0)

    a, b = pred.T
    right = decide(a, b) == labels
    changed = stable = 0
    for flag in (4, 2, 1):
        one = np.where((np.arange(len(labels)) & flag) == 0)[0]
        two = one + flag
        hit = right[one] & right[two]
        shift = labels[one] != labels[two]
        changed += int(sum(hit & shift))
        stable += int(sum(hit & ~shift))
    return [int(sum(right & (labels == i))) for i in range(3)] + [
        int(right.sum()),
        changed,
        stable,
        int(right.reshape(-1, 8).all(1).sum()),
        int((decide(-a, b) == labels).sum()),
        int((decide(a, -b) == labels).sum()),
    ]


def width(j):
    if j not in SITES:
        raise ValueError("Unknown block")
    return depth.FINAL if j == depth.LAYERS else depth.D


def normalized(raw, j):
    import numpy as np

    x = raw[:, j * depth.D : j * depth.D + width(j)].astype(float)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.min(norm) <= 0 or not np.isfinite(norm).all():
        raise ValueError("Invalid state")
    return x / norm


def evaluate(rows):
    # The recordings append the original order after the reordered one.
    if len(rows) != 2 * depth.HELD:
        raise ValueError("Unexpected sample count")
    return [actions(rows[depth.HELD :]), actions(rows[: depth.HELD])]


def ensure_bounds(values, limits):
    if any(
        type(x) != int or x < 0 or x > n for x, n in zip(values, limits, strict=True)
    ):
        raise ValueError("Invalid aggregate")


def checked(c, file=None):
    import array

    result = STORE.load(file or marker(c), config(c))
    for key, n in (("validation", 128), ("held", 2 * depth.HELD)):
        if len(result[key]) != len(SITES):
            raise ValueError("Missing site")
        for site in result[key]:
            if len(site) != 3:
                raise ValueError("Missing factor")
            for counts in site:
                ensure_bounds(counts, [n, n // 2, n // 2])
                hits, moved, both = counts
                if both > moved or hits < 2 * both or hits > n // 2 + both:
                    raise ValueError("Impossible pair counts")
    expected = (
        choose(result["validation"]) if c == CUTS[0] else checked(CUTS[0])["sites"]
    )
    if result["sites"] != expected or set(result["results"]) != set(METHODS):
        raise ValueError("Changed selection")
    size = sum(width(j) + 1 for j in expected)
    for method in METHODS:
        p = path(c, method)
        values = array.array("f", p.read_bytes())
        if (
            len(values) != size
            or not all(map(math.isfinite, values))
            or checksum(p) != result["files"][method]
        ):
            raise ValueError("Changed projection")
        for counts in result["results"][method]:
            ensure_bounds(counts, [192, 96, 96, 384, 288, 288, 48, 384, 384])
            if sum(counts[:3]) != counts[3]:
                raise ValueError("Incorrect action count")
        if len(result["results"][method]) != 2:
            raise ValueError("Missing order")
    return result


def fit(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    raw = np.memmap(
        depth.checked(c), mode="r", dtype="<f4", shape=(depth.N, depth.STRIDE // 4)
    )
    logs = np.array([v[2:] for v in coach.checked(True)])
    train, dev = split()
    if logs.shape != (depth.TRAIN, 4) or len(train) != 768 or len(dev) != 128:
        raise ValueError("Misaligned groups")
    labels = signs(len(train))
    validation = []
    for j in SITES:
        x = normalized(raw[: depth.TRAIN], j)
        validation.append(metrics(project(x[dev], estimate(x[train], labels))))
    selection = choose(validation) if c == CUTS[0] else checked(CUTS[0])["sites"]
    print("Locked blocks on training groups", c, selection, flush=True)
    y = targets(logs)
    held = []
    saved = {}
    for j in SITES:
        x = normalized(raw, j)
        w = estimate(x[: depth.TRAIN], y)
        held.append(metrics(project(x[depth.TRAIN :], w[:3])))
        if j in selection:
            saved[j] = w
    ROOT.mkdir(parents=True, exist_ok=True)
    files = {}
    scores = {}
    for method, index in zip(METHODS, (0, 3, 5), strict=True):
        rows = [saved[j][index + k] for k, j in enumerate(selection)]
        output = path(c, method)
        output.write_bytes(np.concatenate(rows).astype("<f4").tobytes())
        files[method] = checksum(output)
        actual = np.fromfile(output, dtype="<f4")
        splits = np.split(actual, [len(rows[0])])
        outcomes = []
        for j, src, w in zip(selection, rows, splits, strict=True):
            if not np.array_equal(src, w):
                raise ValueError("Changed installed projection")
            x = normalized(raw[depth.TRAIN :], j)
            outcomes.append(project(x, w[None, :])[:, 0])
        scores[method] = evaluate(np.column_stack(outcomes))
    if cfg != config(c):
        raise ValueError("Changed inputs")
    doc = {
        "validation": validation,
        "sites": selection,
        "held": held,
        "results": scores,
        "files": files,
    }
    STORE.save(marker(c), cfg, doc, lambda file: checked(c, file))
    print("Verified evidence projections", c, selection, scores, flush=True)


def job(c):
    from campaign import Work

    deps = [depth.marker(c), coach.SOFT]
    if c != CUTS[0]:
        deps.append(marker(CUTS[0]))
    return Work(
        "evidence-axes-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--evidence-axes", c),
        tuple(deps),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit(sys.argv[1])
