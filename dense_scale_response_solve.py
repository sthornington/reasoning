"""Estimate score derivatives in the dense student's output subspace and rotate it."""

import math
from pathlib import Path

import dense_scale_response_probe as probe
import dense_switch_fit as teacher_fit

SCRIPT = Path(__file__)
t = teacher_fit.teacher
d, tr, ctx = probe.d, probe.tr, probe.ctx
AIM, LOCAL, MIX, OPP = "aim", "selfaim", "shuffle", "opposite"
EDITS = AIM, LOCAL, MIX, OPP
ARMS = (ctx.ZERO, ctx.COPY, ctx.QUIET, *EDITS)
DIAGNOSTIC = ARMS[1:]
SEED = 271828


def labels(qs):
    rows = t.checked(t.s.TRAIN)["rows"]
    if len(qs) != probe.N or list(qs) != list(t.s.study()[t.s.TRAIN]):
        raise ValueError("Wrong teacher prompts")
    values = []
    for q, (uid, text, _, complete, _) in zip(qs, rows, strict=True):
        vote = teacher_fit.response(q, text)
        if uid != q.uid or not complete or vote not in (-1, 1):
            raise ValueError("Need complete and matched teacher choices")
        values.append(vote)
    return values


def margins(qs, records):
    import numpy as np

    result = []
    for q, line in zip(qs, records, strict=True):
        yes, no = d.a.SYMBOLS[q.code]
        result.append([r[yes] - r[no] for r in line])
    out = np.array(result)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite preference")
    return out


def responses(qs, name):
    import numpy as np

    rec = probe.checked(name)
    values = margins(qs, rec)
    if values.shape != (len(qs), 9) or not np.array_equal(values[:, 0], values[:, -1]):
        raise ValueError("Changed response panel")
    return values[:, 0], values[:, 2:8]


def effects(qs, step):
    import numpy as np

    axes = []
    baseline = None
    for name in (*probe.AXES, probe.CHECK):
        scores, both = responses(qs, name)
        if baseline is None:
            baseline = scores
        if not np.array_equal(scores, baseline):
            raise ValueError("Different reference scores")
        if name == probe.CHECK:
            return baseline, np.column_stack(axes), both
        axes.append((both[:, ::2] - both[:, 1::2]) / (2 * step))
    raise ValueError("Missing mixtures")


def correlation(predicted, actual):
    import numpy as np

    x, y = np.asarray(predicted), np.asarray(actual)
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Unmatched signal")
    xx, yy, xy = (np.sum(a * b) for a, b in ((x, x), (y, y), (x, y)))
    if min(xx, yy) <= 0:
        raise ValueError("No measurable response")
    return [
        float(np.sum((x - y) ** 2) / yy),
        float(xy / np.sqrt(xx * yy)),
        int((x * y > 0).sum()),
        int(x.size),
    ]


def linear_tests(grad, baseline, both, z):
    tests = {}
    for k, (name, change) in enumerate(
        zip(("evidence", "cycle", "random"), probe.mixtures(z), strict=True)
    ):
        pred = (grad * change).sum(axis=1)
        pos = both[:, 2 * k] - baseline
        neg = both[:, 2 * k + 1] - baseline
        tests[name] = [
            correlation(pred, pos),
            correlation(-pred, neg),
            correlation(pred, (pos - neg) / 2),
        ]
    return tests


def weights(scores, signs):
    import numpy as np

    if signs.shape != scores.shape or not np.all(np.abs(signs) == 1):
        raise ValueError("Nonbinary targets")
    return signs * np.exp(-np.logaddexp(0, scores * signs))


def optimal(z, grad, alpha):
    import numpy as np

    if z.shape != grad.shape or alpha.shape != (len(z),):
        raise ValueError("Invalid score derivatives")
    cross = z.T @ (alpha[:, None] * grad)
    u, s, vt = np.linalg.svd(cross, full_matrices=False)
    if not np.isfinite(s).all() or s[0] <= 0:
        raise ValueError("Missing training information")
    rotation = u @ vt
    score = float(alpha @ ((z @ rotation * grad).sum(axis=1)))
    if not np.allclose(
        rotation.T @ rotation, np.eye(len(rotation)), atol=1.0e-10, rtol=0
    ) or not math.isclose(score, float(s.sum()), rel_tol=1.0e-10):
        raise ValueError("Incorrect orthogonal optimum")
    return rotation, [score, float(s[-1] / s[0])]


def fit(qs, base, grad, z):
    import numpy as np

    truth = np.array(labels(qs), dtype=float)
    local = np.where(base >= 0, 1.0, -1.0)
    shuffled = truth.copy()
    rng = np.random.default_rng(SEED)
    for code in sorted({q.code for q in qs}):
        ids = [i for i, q in enumerate(qs) if q.code == code]
        shuffled[ids] = rng.permutation(truth[ids])
    rotations, info = {}, {}
    for m, v in ((AIM, truth), (LOCAL, local), (MIX, shuffled)):
        rotations[m], diag = optimal(z, grad, weights(base, v))
        info[m] = [int(np.sum(v == truth)), *diag]
    rotations[OPP] = -rotations[AIM]
    return rotations, info, truth


def compare_write(ideal, actual, z, stored):
    import numpy as np

    reference = np.linalg.norm(z, axis=1)
    current = np.linalg.norm(stored, axis=1)
    if not np.all(reference > 0):
        raise ValueError("Missing deployment signal")
    movement = np.linalg.norm(actual - ideal) / np.linalg.norm(ideal)
    magnitude = np.max(np.abs(current / reference - 1))
    return [float(movement), float(magnitude)]


def statistic(qs, base, delta, truth):
    import numpy as np

    choice = base + delta
    correct = truth * choice > 0
    groups = {}
    for value, q in zip(correct, qs, strict=True):
        groups.setdefault((q.group, q.code), []).append(bool(value))
    if any(len(v) != 4 for v in groups.values()):
        raise ValueError("Incomplete response group")
    return [
        int(correct.sum()),
        sum(all(v) for v in groups.values()),
        float(np.mean(truth * choice)),
        float(np.mean(np.logaddexp(0, -truth * choice))),
    ]
