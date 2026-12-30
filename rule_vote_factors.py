"""Separate the question operator and numerical relation using a pair of bias-free readouts."""

import sys

import rule_vote_decode as d
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = d.ROOT / "product"
FIT = ROOT / "select.json"
DONE = ROOT / "scores.json"
METHODS = ("direct", "product")
SCALE = 0.001


def labels(verdict, words):
    import numpy as np

    v = np.asarray(verdict)
    if words not in (3, 4) or not np.isin(v, [-1.0, 1.0]).all() or len(v) % words:
        raise ValueError("Wrong sample or answer")
    op = np.where(np.arange(len(v)) % words == 0, 1.0, -1.0)
    relation = v * op
    if not np.all(relation.reshape(-1, words) == relation[::words, None]):
        raise ValueError("Comparison inconsistent across wordings")
    return np.column_stack([v, op, relation])


def normalize(raw):
    import numpy as np

    x = raw.astype("d")
    return x / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1.0e-5)


def ridge(gram, y):
    import numpy as np

    reg = gram.copy()
    penalty = SCALE * gram.trace() / len(y)
    if not penalty > 0:
        raise ValueError("Zero feature length")
    reg.flat[:: len(y) + 1] += penalty
    return np.linalg.solve(reg, y)


def withheld(x, y):
    import numpy as np

    if len(x) != 216 or y.shape != (216, 3):
        raise ValueError("Wrong fit size")
    gram = x @ x.T
    out = np.zeros_like(y, dtype="d")
    for j in range(12):
        test = np.arange(len(x)) // 18 == j
        out[test] = gram[test][:, ~test] @ ridge(gram[~test][:, ~test], y[~test])
    return out


def choices(scores):
    import numpy as np

    if not np.isfinite(scores).all() or scores.shape[1] != 3:
        raise ValueError("Missing signal")
    return {
        "direct": scores[:, 0],
        "operator": scores[:, 1],
        "relation": scores[:, 2],
        "product": scores[:, 1] * scores[:, 2],
    }


def choose(scores):
    if len(scores) != 26 or any(
        len(r) != 3 or not (0 <= r[0] <= 48 and 0 <= r[1] <= 24 and 0 <= r[2] <= 216)
        for r in scores
    ):
        raise ValueError("Incomplete ranking")
    return max(range(26), key=lambda i: (*scores[i], -i))


def config():
    return {
        "ridge": SCALE,
        "fit": d.train_cfg(),
        "normalization": 1.0e-5,
        "selection": "same-site",
    }


def selected(file=None):
    doc = read(file or FIT)
    data = doc["data"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data) != set(d.WIDTHS)
    ):
        raise ValueError("Different ranking")
    for w in d.WIDTHS:
        for name in METHODS:
            if data[w]["selection"][name] != choose(data[w]["scores"][name]):
                raise ValueError("Wrong selection")
    return data


def select():
    d.tr.checked()
    d.compact.checked()
    y = labels(d.labels(), 3)
    data = {}
    for w in d.WIDTHS:
        states = d.training(w)
        scores = {n: [] for n in METHODS}
        for i in range(26):
            decisions = choices(withheld(normalize(states[:, 2 * i]), y))
            for name in METHODS:
                scores[name].append(d.score(decisions[name], y[:, 0]))
        selected_sites = {k: choose(v) for k, v in scores.items()}
        data[w] = {"scores": scores, "selection": selected_sites}
        print(
            "Selection",
            w,
            {k: [i, scores[k][i], scores[k][25]] for k, i in selected_sites.items()},
            flush=True,
        )
    ROOT.mkdir(exist_ok=True, parents=True)
    tmp = FIT.with_suffix(".pending")
    write(tmp, {"config": config(), "data": data, "digest": digest(data)})
    selected(tmp)
    tmp.replace(FIT)


def sites(entry):
    return sorted(set(entry["selection"].values()) | {25})


def transfer_config():
    return {
        "fit": read(FIT)["digest"],
        "inputs": d.pos.PIN,
        "origins": [read(d.marker(w))["hashes"] for w in d.WIDTHS],
    }


def checked(file=None):
    doc = read(file or DONE)
    entries = selected()
    data = doc["data"]
    if (
        doc["config"] != transfer_config()
        or digest(data) != doc["digest"]
        or set(data) != set(d.WIDTHS)
    ):
        raise ValueError("Wrong independent comparison")
    for width in d.WIDTHS:
        if set(data[width]) != {str(site) for site in sites(entries[width])}:
            raise ValueError("Missing selected site")
        for result in data[width].values():
            if set(result) != {"direct", "operator", "relation", "product"} or any(
                len(r) != 864 or any(type(z) != int or z not in (-1, 1) for z in r)
                for r in result.values()
            ):
                raise ValueError("Unknown decisions")
            if any(
                a * b != c
                for a, b, c in zip(
                    result["operator"],
                    result["relation"],
                    result["product"],
                    strict=True,
                )
            ):
                raise ValueError("Inconsistent factors")
    return data


def evaluate():
    import numpy as np

    d.tr.checked()
    d.compact.checked()
    y = labels(d.labels(), 3)
    selected_sites = selected()
    data = {}
    for w in d.WIDTHS:
        d.checked_capture(w)
        states = d.training(w)
        test = np.memmap(
            d.trace(w), mode="r", dtype="<f4", shape=(864, d.tr.STRIDE // 4)
        )
        data[w] = {}
        for site in sites(selected_sites[w]):
            x = normalize(states[:, 2 * site])
            basis = x.T @ ridge(x @ x.T, y)
            start = 2 * site * 3072
            x2 = normalize(test[:, start : start + 3072])
            results = choices(x2 @ basis)
            if any((values == 0).any() for values in results.values()):
                raise ValueError("Tied factor on test")
            data[w][str(site)] = {
                k: np.where(v > 0, 1, -1).tolist() for k, v in results.items()
            }
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": transfer_config(), "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)


def jobs():
    from campaign import Work

    yield Work(
        "vote-product-select",
        FIT,
        ("./torch-run", "rule_vote_factors.py", "select"),
        (d.TRAIN, d.tr.DONE, d.compact.DONE),
    )
    yield Work(
        "vote-product-observe",
        DONE,
        ("./torch-run", "rule_vote_factors.py", "observe"),
        (FIT, d.DONE),
    )


if __name__ == "__main__":
    {"select": select, "observe": evaluate}[sys.argv[1]]()
