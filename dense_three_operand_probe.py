"""Diagnose which pieces of a decision are linearly readable across new scenarios."""

import sys
from collections import defaultdict

import dense_three_mix_fit as fit

RIDGE = 0.001
LABELS = (
    "left",
    "right",
    "query",
    "asked",
    "other",
    "rule",
    "code",
    "joint-rule",
    "direct",
)
MODES = (*LABELS, "choose", "factored", "select-three", "centered", "other-query")
SCOPES = ("task", "projected", "pooled")


def targets(keys):
    """Privileged synthetic labels for probes only. Never sent to the model."""
    import numpy as np

    rows = []
    for _, _, a, b, q, d, code in keys:
        if any(i not in (0, 1) for i in (a, b, q, d)) or code not in fit.data.s.CODES:
            raise ValueError("Unknown condition")
        left, right = 2 * a - 1, 2 * b - 1
        wanted, other = (right, left) if q else (left, right)
        rule, alphabet = 2 * d - 1, -1 if code == "ba" else 1
        rows.append(
            [
                left,
                right,
                1 - 2 * q,
                wanted,
                other,
                rule,
                alphabet,
                rule * alphabet,
                wanted * rule * alphabet,
            ]
        )
    return np.tile(np.array(rows, dtype=float), (4, 1))


def predict(x, labels, fold):
    """Solve on complete training worlds. No centering across worlds or test rows."""
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    if len(x) != len(labels) or len(x) != len(fold) or set(fold) != {0, 1, 2, 3}:
        raise ValueError("Mismatched fold identities")
    result = np.full(labels.shape, np.nan, dtype=float)

    def solve(g, y, n):
        g.flat[:: len(g) + 1] += RIDGE * g.trace() / n
        return cho_solve(cho_factor(g, lower=True), y)

    for i in range(4):
        train = fold != i
        z = x[train]
        v = labels[train]
        if len(z) > x.shape[1]:
            w = solve(z.T @ z, z.T @ v, len(z))
        else:
            w = z.T @ solve(z @ z.T, v, len(z))
        result[~train] = x[~train] @ w
    if not np.isfinite(result).all():
        raise ValueError("Missing prediction")
    return result


def groups(keys):
    """One view, fixed scenario, request, rule and code. Vary both facts."""
    import numpy as np

    cells = defaultdict(dict)
    for i, (kind, n, x, y, q, r, c) in enumerate(keys):
        a, b = (y, x) if q else (x, y)
        cells[kind, n, q, r, c][2 * a + b] = i
    if (
        not cells
        or 4 * len(cells) != len(keys)
        or any(set(v) != set(range(4)) for v in cells.values())
    ):
        raise ValueError("Incomplete evidence quartet")
    return np.array([[v[j] for j in range(4)] for v in cells.values()])


def analyze(keys, raw, labels):
    import numpy as np

    if (
        len(raw) != 4 * len(keys)
        or raw.shape != labels.shape
        or raw.shape[1] != len(LABELS)
    ):
        raise ValueError("Inconsistent probe data")
    idx = groups(keys)
    p = dict(zip(LABELS, raw.T, strict=True))
    y = dict(zip(LABELS, labels.T, strict=True))
    wanted = y["asked"]
    read = np.where(p["query"] > 0, p["left"], p["right"])
    opposite = np.where(p["query"] > 0, p["right"], p["left"])
    centered = p["asked"].copy().reshape(4, -1)
    centered[:, idx] -= centered[:, idx].mean(2, keepdims=True)
    centered = centered.ravel()
    p.update(
        {
            "choose": read,
            "factored": p["asked"] * p["rule"] * p["code"],
            "select-three": read * p["rule"] * p["code"],
            "centered": centered,
            "other-query": opposite,
        }
    )
    y.update(
        {
            "choose": wanted,
            "factored": y["direct"],
            "select-three": y["direct"],
            "centered": wanted,
            "other-query": wanted,
        }
    )
    same = y["left"] == y["right"]
    if same.sum() != len(labels) // 2:
        raise ValueError("Unbalanced agreement")
    results = {}
    for name in MODES:
        hit = p[name] * y[name] > 0
        cells = hit.reshape(4, -1)[:, idx]
        results[name] = [
            int(hit.sum()),
            int(hit[same].sum()),
            int(hit[~same].sum()),
            int(hit.reshape(4, -1).all(0).sum()),
            int(cells.all(2).sum()),
            int(cells.all((0, 2)).sum()),
        ]
    # Centering changes only a per-quartet offset and must preserve every contrast.
    original = p["asked"].reshape(4, -1)[:, idx]
    recentered = centered.reshape(4, -1)[:, idx]
    if not np.allclose(np.diff(original, axis=2), np.diff(recentered, axis=2)):
        raise ValueError("Centering changed a contrast")
    return results


def changes(keys, raw):
    """Hold the query, rule and code fixed while changing one fact at a time."""
    import numpy as np

    idx = groups(keys)
    requested = raw[:, LABELS.index("asked")].reshape(4, -1)[:, idx]
    q = raw[:, LABELS.index("query")]
    selected = np.where(q > 0, raw[:, 0], raw[:, 1]).reshape(4, -1)[:, idx]
    result = {}
    for label, v in (("asked", requested), ("choose", selected)):
        # Columns are 00, 01, 10 and 11 in requested/other order.
        relevant = v[:, :, [2, 3]] - v[:, :, [0, 1]]
        unrelated = v[:, :, [1, 3]] - v[:, :, [0, 2]]
        separate = np.min(v[:, :, 2:], axis=2) > np.max(v[:, :, :2], axis=2)
        result[label + "-change"] = [
            int((relevant > 0).sum()),
            int((relevant > 0).all(0).sum()),
            int((relevant.min(2) > np.abs(unrelated).max(2)).sum()),
            int(separate.sum()),
            int(separate.all(0).sum()),
            int(((v[:, :, :2].max(2) < 0) & (v[:, :, 2:].min(2) > 0)).all(0).sum()),
        ]
    return result


def load(c):
    import numpy as np

    fit.checked(c)
    x0, _, _, guard = fit.old.load(c)
    more = [
        fit.states(fit.inputs.instrument().stage(p, c).checked())[0]
        for p in fit.inputs.PANELS
    ]
    x = np.stack([*x0, *more])
    keys = fit.data.pairs(fit.data.questions())
    return x, sorted(keys, key=keys.get), guard


def run(c):
    import numpy as np

    x, keys, guard = load(c)
    labels = targets(keys)
    fold = np.tile([k[1] % 4 for k in keys], 4)
    z = fit.solver.project(x.reshape(len(labels), -1), guard)
    pooled = predict(z, labels, fold)
    for kind in fit.data.panel.FAMILIES:
        ids = [k[0] == kind for k in keys]
        mask = np.tile(ids, 4)
        part = [k for k, t in zip(keys, ids, strict=True) if t]
        task = predict(x[:, ids].reshape(mask.sum(), -1), labels[mask], fold[mask])
        projected = predict(z[mask], labels[mask], fold[mask])
        for scope, pred in zip(SCOPES, (task, projected, pooled[mask]), strict=True):
            result = analyze(part, pred, labels[mask])
            move = changes(part, pred)
            if any(
                move[k + "-change"][-1] != result[k][-1] for k in ("asked", "choose")
            ):
                raise ValueError("Unmatched threshold diagnostic")
            for method, counts in (result | move).items():
                print(c, kind, scope, method, *counts, flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:]:
            raise ValueError("No arguments")
        for cut in fit.CUTS:
            run(cut)
