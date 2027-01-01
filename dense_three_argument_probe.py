"""Measure recoverable digits with grouped splits on frozen command traces."""

import dense_three_route_trace as trace

FIELDS = ("month", "card", "value")
RIDGES = (0.001, 0.03, 0.3)


def slot(tag, offset):
    # Leading zero of month and punctuation are fixed by the generator.
    if tag == "WEB" and offset == 9:
        return 0
    if tag in ("YES", "NO") and offset in (2, 3, 4, 6, 8):
        return 1 + (2, 3, 4, 6, 8).index(offset)
    return -1


def design():
    import numpy as np

    later = [t for t in trace.commands.manifest()[0] if t[3]]
    kept = []
    for i, (subject, _, tag, offset, part, target, _) in enumerate(later):
        pos = slot(tag, offset)
        if pos >= 0:
            if part != "argument" or target not in range(1048, 1058):
                raise ValueError("Wrong token for digit")
            kept.append((2 * trace.probe.N + i, subject, pos, target - 1048))
    rows, groups, slots, digits = np.array(kept).T
    for g in range(24):
        expected = np.array([1, 2, 2, 2, 2, 2]) * (2 if g < 12 else 1)
        if not np.array_equal(np.bincount(slots[groups == g]), expected):
            raise ValueError("Unexpected subject balance")
        if any(len(set(digits[(slots == k) & (groups == g)])) != 1 for k in range(6)):
            raise ValueError("Inconsistent digits within a subject")
    return rows, groups, slots, digits


def predictions(k, groups, slots, digits):
    import numpy as np

    ans = np.full((1 + len(RIDGES), len(k)), -1, dtype=int)
    labels = np.eye(10)[digits]
    for fold in range(7):
        test = groups // 2 == fold if fold < 6 else groups >= 12
        train = (groups < 12) & ~test
        if not test.any():
            continue
        for pos in np.unique(slots[test]):
            chosen = train & (slots == pos)
            ans[0, test & (slots == pos)] = labels[chosen].sum(0).argmax()
        gram = k[train][:, train]
        for i, ridge in enumerate(RIDGES, 1):
            weights = np.linalg.solve(gram + ridge * np.eye(len(gram)), labels[train])
            ans[i, test] = (k[test][:, train] @ weights).argmax(1)
    if (ans < 0).any():
        raise ValueError("Incomplete predictions")
    return ans


def score(key, data):
    import numpy as np

    rows, group, pos, digits = data
    width = trace.d.FEATURES
    trace_file = trace.checked(key)
    raw = np.memmap(trace_file, mode="r", dtype="<f4", shape=(trace.N, width + 9))
    h = raw[rows, :width].astype(float)
    h /= np.linalg.norm(h, axis=1)[:, None]
    if not np.isfinite(h).all():
        raise ValueError("Invalid state")
    pred = predictions(h @ h.T, group, pos, digits)
    right = pred == digits
    for label, selected in (("development", group < 12), ("other", group >= 12)):
        print(
            key,
            label,
            int(selected.sum()),
            "frequency and ridge",
            right[:, selected].sum(1).tolist(),
        )
        for field, mask in zip(
            FIELDS, [pos == 0, (pos >= 1) & (pos <= 3), pos >= 4], strict=True
        ):
            took = selected & mask
            print(field, int(took.sum()), right[:, took].sum(1).tolist())
        print(
            "all digits by subject",
            [
                sum(bool(a[group == g].all()) for g in np.unique(group[selected]))
                for a in right
            ],
        )
    return right


if __name__ == "__main__":
    import numpy as np

    from route_revision import report_identifiers

    with report_identifiers():
        data = design()
        a, b = (score(key, data) for key in ("keep4", "keep7"))
        for subjects in (range(12), range(12, 24)):
            delta = [
                int(a[2, data[1] == g].sum()) - int(b[2, data[1] == g].sum())
                for g in subjects
            ]
            print(
                "2.01B ahead, tied, behind",
                np.bincount(np.sign(delta) + 1, minlength=3)[::-1].tolist(),
            )
