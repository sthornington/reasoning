"""Fit three independent query coordinates for copying contiguous positions."""

import dense_three_address_trace as trace

tr = trace.p.tr
KEY = "keep7"


def normalize(x):
    import numpy as np

    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or not np.all(norm > 0):
        raise ValueError("Invalid state for copy head")
    return x / norm


def frames():
    import numpy as np

    data = np.memmap(
        tr.checked(KEY), dtype="<f4", mode="r", shape=(tr.N, tr.d.FEATURES + 9)
    )
    z = normalize(data[:, : tr.d.FEATURES].astype(float))
    terms = [r for r in tr.commands.manifest()[0] if r[3]]
    labels = np.array(
        [0] * 768
        + [
            r[3] - 1 if r[2] in ("YES", "NO") and r[3] in (2, 3, 4) else 0
            for r in terms
        ]
    )
    groups = np.array([i // 32 for i in range(768)] + [r[0] for r in terms])
    earlier = normalize(tr.f.data(KEY)[0])
    guards = np.vstack((earlier[:1056], earlier[1440:]))
    if groups.shape != (tr.N,) or guards.shape != (1632, tr.d.FEATURES):
        raise ValueError("Changed training counts")

    def split(train):
        use = groups < 12 if train else groups >= 12
        k = z[use]
        y = labels[use]
        if train:
            k = np.vstack((k, guards))
            y = np.r_[y, np.zeros(len(guards), int)]
        if np.bincount(y).tolist() != (
            [2616, 48, 48, 48] if train else [684, 24, 24, 24]
        ):
            raise ValueError("Missing command positions")
        return k, y

    return split(True), split(False)


def fit(states, labels, ridge=0.001):
    import numpy as np

    if set(labels) != {0, 1, 2, 3} or ridge <= 0 or len(states) != len(labels):
        raise ValueError("Expected three output coordinates and controls")
    gram = states @ states.T
    gram.flat[:: len(states) + 1] += ridge
    return states.T @ np.linalg.solve(gram, np.eye(4)[labels, 1:])


def measure(scores, labels):
    import numpy as np

    chosen = np.where(scores.max(axis=1) >= 0.5, scores.argmax(axis=1) + 1, 0)
    return [
        int(q.sum())
        for q in (
            (chosen == labels) & (labels != 0),
            (chosen != 0) & (labels != 0) & (chosen != labels),
            (chosen != 0) & (labels == 0),
        )
    ]
