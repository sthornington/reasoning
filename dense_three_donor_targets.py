"""Transfer how much a teacher preference depends on the changed premise."""

import dense_three_donor as teacher

OUTPUT, SWAP, FLIP, FREE = EDITS = ("output", "donor", "reversed", "free")
RIDGE = 0.01


def votes(qs, scores, arm):
    """One signed score per premise. Only pairing, rule and predictions are used."""
    from collections import defaultdict

    if arm not in (OUTPUT, *teacher.ARMS[1:-1]):
        raise ValueError("Expected an output or intervention contrast")
    by_key = {(q.group, q.direction, q.side): i for i, q in enumerate(qs)}
    if (
        len(by_key) != len(qs)
        or any(q.code != "word" for q in qs)
        or any(
            len(scores[k]) != len(qs)
            for k in (teacher.NATIVE, teacher.RESTORE, arm)
            if k != OUTPUT
        )
    ):
        raise ValueError("Unexpected teacher ordering")

    def native(i):
        return (scores[teacher.NATIVE][i] + scores[teacher.RESTORE][i]) / 2

    out = defaultdict(float)
    for i, q in enumerate(qs):
        j = by_key[q.group, q.direction, 1 - q.side]
        before = native(i) - native(j)
        # Antisymmetric projection of the intervention effect. For a perfect
        # exchange this equals the cross-prompt margin, including its magnitude.
        contrast = (
            before
            if arm == OUTPUT
            else (before - (scores[arm][i] - scores[arm][j])) / 2
        )
        out[q.group, q.side] += (2 * q.direction - 1) * contrast / 4
    if len(out) * 2 != len(qs):
        raise ValueError("Missing complementary instructions")
    return dict(out)


def targets(qs, teacher_qs, scores):
    import numpy as np

    values = []
    for label in (OUTPUT, str(teacher.SITE)):
        m = votes(teacher_qs, scores, label)
        x = np.array([m[q.group, q.side] for q in qs])
        if not np.isfinite(x).all() or not np.any(x):
            raise ValueError("Degenerate teacher response")
        values.append(x)
    # Invert entire problems, including all codes, views and instructions.
    signs = np.array([1 if int(q.group.rsplit("-", 1)[1]) % 2 else -1 for q in qs])
    return np.column_stack([*values, values[1] * signs, values[1]])


def solve(z, up, guard, labels, ridge=RIDGE):
    """Fit on normalized inputs. Keep the change orthogonal to command prefixes."""
    import numpy as np

    if (
        z.ndim != 2
        or up.shape != (len(z),)
        or guard.ndim != 2
        or guard.shape[1] != z.shape[1]
        or labels.shape != (len(z), len(EDITS))
        or ridge <= 0
        or any(not np.isfinite(a).all() for a in (z, up, guard, labels))
    ):
        raise ValueError("Mismatched calibration")
    magnitude = np.sqrt(np.mean(up**2))
    norms = np.sqrt(np.mean(labels**2, axis=0))
    if not min(norms) > 0 or not magnitude > 0:
        raise ValueError("Empty transfer")
    goal = labels * (magnitude / norms)
    _, s, vh = np.linalg.svd(guard, full_matrices=False)
    q = vh[s > s[0] * 1e-10].T
    if q.shape[1] == 0 or q.shape[1] >= z.shape[1]:
        raise ValueError("No usable guard subspace")
    clean = z - (z @ q) @ q.T
    shifts = []
    for x, indices in ((clean, slice(0, 3)), (z, slice(3, 4))):
        k = x @ x.T
        k.flat[:: len(k) + 1] += ridge * k.trace() / len(k)
        shifts.append(x.T @ np.linalg.solve(k, goal[:, indices] - up[:, None]))
    if np.max(np.abs(guard @ shifts[0])) > 1e-6:
        raise ValueError("Guard leakage before storage")
    return np.column_stack(shifts), goal, q.shape[1]
