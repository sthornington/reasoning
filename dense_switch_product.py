"""Can two projections at a gated feed-forward input recover symbolic decisions?"""

import math
from pathlib import Path

import dense_switch_fit as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s, c, r, j = f.s, f.c, f.r, f.j
SCRIPT = Path(__file__)
READY = s.ROOT / "product.json"
LAYERS = tuple(range(26))
METHODS = ("direct", "product", "reversed")
RIDGE = 0.01


def config():
    return {
        "driver": checksum(SCRIPT),
        "signals": checksum(f.SCRIPT),
        "teacher": read(f.teacher.marker(s.TRAIN))["digest"],
        "inputs": read(r.marker(c.BASE))["digest"],
        "panel": read(s.SEAL)["digest"],
    }


def fold(q):
    return int(q.group.rsplit("-", 1)[1])


def labels(train, rows):
    import numpy as np

    y = []
    for q, (uid, text, _, done, _) in zip(train, rows, strict=True):
        a = f.response(q, text)
        if not done or not a or q.uid != uid or not q.group.startswith(s.TRAIN + "-"):
            raise ValueError("Missing training verdict")
        direction = 1 if q.direction else -1
        sign = -1 if q.code == "ba" else 1
        control = -1 if fold(q) % 2 == 0 else 1
        y.append(
            [
                a * sign,
                a * direction,
                direction * sign,
                control * a * direction,
                control * direction * sign,
            ]
        )
    return np.array(y, dtype=float)


def vectors(path):
    import numpy as np

    data = np.memmap(
        path,
        dtype="<f4",
        mode="r",
        shape=(r.TOTAL + len(r.REPEATS), c.trace.stride(c.W) // 4),
    )
    w = c.base.DIMS[c.W]
    for layer in LAYERS:
        x = data[: r.TOTAL, 2 * layer * w : (2 * layer + 1) * w].astype(float)
        lengths = np.linalg.norm(x, axis=1, keepdims=True)
        if not np.isfinite(lengths).all() or (lengths <= 0).any():
            raise ValueError("Invalid input state")
        yield layer, x / lengths


def fit(gram, rows, y):
    import numpy as np

    g = gram[np.ix_(rows, rows)]
    return np.linalg.solve(g + RIDGE * g.diagonal().mean() * np.eye(len(g)), y[rows])


def cross(x, y, folds):
    import numpy as np

    if x.shape[0] != len(y) or len(folds) != len(y) or set(folds) != set(range(8)):
        raise ValueError("Changed development rows")
    gram = x @ x.T
    out = np.empty_like(y)
    for k in range(8):
        test = folds == k
        out[test] = gram[np.ix_(test, ~test)] @ fit(gram, ~test, y)
    return out


def scores(z):
    return {
        "direct": z[:, 0],
        "product": z[:, 1] * z[:, 2],
        "reversed": z[:, 3] * z[:, 4],
    }


def complete(qs, right):
    if len(qs) != len(right):
        raise ValueError("Missing decisions")
    yes = {
        (q.group, q.side, q.direction, q.code)
        for q, v in zip(qs, right, strict=True)
        if v
    }
    pairs = {(g, h, k) for g, h, d, k in yes if d and (g, h, 0, k) in yes}
    letters = {(g, h) for g, h, k in pairs if k == "ab" and (g, h, "ba") in pairs}
    all_codes = {(g, h) for g, h in letters if (g, h, "word") in pairs}
    solved = {g for g, h in all_codes if h and (g, 0) in all_codes}
    return [len(solved), len(letters), len(yes)]


def rank(train, y, z):
    return {m: complete(train, y[:, 0] * v > 0) for m, v in scores(z).items()}


def select(folds):
    return {m: max(LAYERS, key=lambda k: (folds[k][m], -k)) for m in METHODS}


def finite(mat, n):
    return len(mat) == n and all(
        len(z) == 5 and all(map(math.isfinite, z)) for z in mat
    )


def checked(file=READY):
    doc = j.c.load(file, config())
    cv = doc["folds"]
    pick = select(cv)
    if (
        len(cv) != len(LAYERS)
        or doc["pick"] != pick
        or set(doc["results"]) != {str(k) for k in pick.values()}
    ):
        raise ValueError("Changed layer selection")
    for item in cv:
        for m in METHODS:
            a, b, d = item[m]
            if not (0 <= a <= 24 and 2 * a <= b <= 48 and 4 * b <= d <= 288):
                raise ValueError("Impossible development counts")
    for result in doc["results"].values():
        if (
            not finite(result["scores"], r.TOTAL - r.N)
            or len(result["hash"]) != 64
            or not 0 <= result["error"] < 1e-7
        ):
            raise ValueError("Invalid reconstructed predictions")
    return doc


def run():
    import numpy as np

    if READY.is_file():
        return checked()
    cfg = config()
    r.checked(c.BASE, verify=True)
    train = s.study()[s.TRAIN]
    y = labels(train, f.teacher.checked(s.TRAIN)["rows"])
    folds = np.array([fold(q) for q in train])
    path = r.marker(c.BASE).with_suffix(".bin")
    cv = []
    for layer, x in vectors(path):
        cv.append(rank(train, y, cross(x[: r.N], y, folds)))
    pick = select(cv)
    results = {}
    for layer, x in vectors(path):
        if layer not in pick.values():
            continue
        train_x = x[: r.N]
        coeff = fit(train_x @ train_x.T, np.arange(r.N), y)
        w = train_x.T @ coeff
        out = x[r.N :] @ w
        alt = (x[r.N :] @ train_x.T) @ coeff
        results[str(layer)] = {
            "hash": digest(w.tolist()),
            "scores": out.tolist(),
            "error": float(np.max(np.abs(out - alt))),
        }
    data = {"folds": cv, "pick": pick, "results": results}
    j.c.save(READY, cfg, data, checked)
    print(
        "Verified decision factors",
        [(k, p, cv[p][k]) for k, p in pick.items()],
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "forms-product",
        READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--forms-product"),
        (r.marker(c.BASE), f.teacher.marker(s.TRAIN)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
