"""A shared learned key applied to twelve learned token values in a dense student."""

import math
import re
from functools import lru_cache

import rule_keys as cap
import rule_readout as probe
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r = cap.r
ROOT = cap.ROOT / "contrast"
DONE = ROOT / "fit.json"
RIDGE = r.b.a.RIDGE
NAMES = r.b.m.r.NAMES
LEXICON = r.b.m.r.live.LAB / r.b.m.r.live.STUDENTS["core"] / "model" / "tokenizer.json"
TEST = "Fifth"
METHODS = ("mean", "last", "covariance", "heads", "other rule", "other clues")


def job():
    from campaign import Work

    return Work(
        "rule-covary",
        DONE,
        ("./torch-run", "rule_covary.py"),
        tuple(cap.marker(p) for p in cap.PANELS),
    )


def config():
    with r.trial.mix.source_snapshot():
        train = r.b.a.teaching()
        if set(train) != set(r.TRAIN) or TEST in train:
            raise ValueError("Test cases in calibration")
        for panel in train:
            if read(r.marker(panel))["config"]["teacher"] != train[panel]:
                raise ValueError("Wrong reference scores")
        return {
            "version": 1,
            "train": train,
            "ridge": RIDGE,
            "inputs": {p: cap.checked(p)["states"] for p in cap.PANELS},
            "tokenizer": checksum(LEXICON),
            "test": TEST,
            "layers": list(cap.LAYERS),
            "methods": list(METHODS),
            "teacher": read(r.marker(TEST))["config"]["teacher"],
        }


def features(panel, layer, ids):
    import numpy as np

    doc = read(cap.marker(panel))
    n = doc["config"]["lengths"]
    site = cap.LAYERS.index(layer)
    a = np.memmap(cap.states(panel), dtype=np.float32, mode="r").reshape(-1, 3072)
    start = np.cumsum([0, *n[:-1]]) * len(cap.LAYERS)
    return [a[start[i] + site * n[i] : start[i] + (site + 1) * n[i]] for i in ids]


def mentions(pieces, text):
    import numpy as np

    full = "".join(pieces)
    if not full.endswith(text):
        raise ValueError("Tokenizer did not reconstruct training prompt")
    ends = np.cumsum(list(map(len, pieces)))
    y = np.zeros((len(pieces), 12))
    for m in re.finditer(r"\b(" + "|".join(NAMES) + r")\b", text):
        offset = m.end() + len(full) - len(text)
        j = int(np.searchsorted(ends, offset))
        if ends[j] != offset or y[j].any():
            raise ValueError("Ambiguous mention")
        y[j, NAMES.index(m[0])] = 1
    if (y.sum(axis=0) > 0).sum() != 4 or y.sum() != 12:
        raise ValueError("Incomplete training labels")
    return y


def roles(panel):
    qs = r.PANELS[panel].questions()
    return probe.labels(r.b.m.identities(qs))[:, 12:24]


def training(cfg):
    import numpy as np
    from tokenizers import Tokenizer

    if set(cfg["train"]) != set(r.TRAIN):
        raise ValueError("Wrong training set")
    tokenizer = Tokenizer.from_file(str(LEXICON))
    piece = lru_cache(maxsize=4096)(lambda t: tokenizer.decode([t]))
    indices = {}
    labels = []
    targets = []
    for panel in r.TRAIN:
        ids = [2 * i + j for i in cfg["train"][panel] for j in (0, 1)]
        indices[panel] = ids
        qs = r.PANELS[panel].questions()
        seqs = r.b.g.panel_prompts(r.PANELS[panel])
        for i in ids:
            labels.append(mentions([piece(t) for t in seqs[i][1][:-3]], qs[i].prompt))
        targets.append(roles(panel)[ids])
    return indices, labels, np.vstack(targets)


def ridge(x, y):
    """Return the raw linear map and intercept, regularizing standardized features."""
    import numpy as np

    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if len(a) != len(b) or a.ndim != 2 or b.ndim != 2 or not np.isfinite(b).all():
        raise ValueError("Incompatible targets")
    mean = a.mean(0)
    scale = a.std(0)
    if not scale.max() > 0 or not np.isfinite(scale).all():
        raise ValueError("Degenerate features")
    scale = np.maximum(scale, 1e-6 * scale.max())
    z = (a - mean) / scale
    mu = b.mean(0)
    if len(z) <= z.shape[1]:
        gram = z @ z.T
        gram.flat[:: len(gram) + 1] += RIDGE * gram.trace() / len(z)
        w = z.T @ np.linalg.solve(gram, b - mu)
    else:
        gram = z.T @ z
        gram.flat[:: len(gram) + 1] += RIDGE * gram.trace() / len(z)
        w = np.linalg.solve(gram, z.T @ (b - mu))
    w /= scale[:, None]
    return w, mu - mean @ w


def values(xs, ys):
    """Accumulate the value regression without retaining a dense token design."""
    import numpy as np

    if (
        not xs
        or len(xs) != len(ys)
        or any(len(x) != len(y) for x, y in zip(xs, ys, strict=True))
    ):
        raise ValueError("Unaligned tokens")
    width = xs[0].shape[1]
    n = sum(map(len, xs))
    avg = sum(x.sum(0, dtype=np.float64) for x in xs) / n
    target = sum(y.sum(0, dtype=np.float64) for y in ys) / n
    gram = np.zeros((width, width))
    cross = np.zeros((width, len(target)))
    for j in range(0, len(xs), 32):
        a = np.vstack(xs[j : j + 32]) - avg
        b = np.vstack(ys[j : j + 32]) - target
        gram += a.T @ a
        cross += a.T @ b
    variance = gram.diagonal() / n
    if not variance.max() > 0:
        raise ValueError("Degenerate token activations")
    variance = np.maximum(variance, variance.max() * 1e-12)
    gram.flat[:: width + 1] += RIDGE * (gram.diagonal() / variance).sum() / n * variance
    return np.linalg.solve(gram, cross)


def centered(x):
    return x - x.mean(axis=0)


def moments(x, v):
    import numpy as np

    a = np.asarray(x, dtype=np.float64)
    return centered(a @ v).T @ centered(a)


def heads(logits, v):
    import numpy as np

    if logits.shape != (len(v),) or not np.isfinite(logits).all():
        raise ValueError("Different key and value lengths")

    def probabilities(s):
        y = np.exp(s - s.max())
        return y / y.sum()

    return (probabilities(logits) - probabilities(-logits)) @ v


def train(xs, ys, target):
    import numpy as np

    v = values(xs, ys)
    m = np.vstack([moments(x, v) for x in xs])
    if target.shape != (len(xs), 12):
        raise ValueError("Incomplete paired targets")
    key, _ = ridge(m, target.reshape(-1, 1))
    k = key[:, 0]
    scale = max(abs(centered(x @ k)).max() for x in xs)
    if not 0 < scale < math.inf:
        raise ValueError("Invalid key scale")
    return v, k, scale


def vectors(xs, kind):
    import numpy as np

    if kind not in ("mean", "last"):
        raise ValueError("Unknown baseline")
    return np.stack(
        [x.mean(0, dtype=np.float64) if kind == "mean" else x[-1] for x in xs]
    )


def predict(xs, ys, target, test):
    import numpy as np

    v, k, scale = train(xs, ys, target)
    result = {}
    for kind in ("mean", "last"):
        w, b = ridge(vectors(xs, kind), target)
        result[kind] = vectors(test, kind) @ w + b
    result["covariance"] = np.stack([moments(x, v) @ k for x in test])
    result["heads"] = np.stack(
        [heads(x @ k / scale, x @ v) * len(x) * scale / 2 for x in test]
    )
    for key, shift in (("other rule", 1), ("other clues", 2)):
        result[key] = result["heads"][np.arange(len(test)) ^ shift]
    return result, (v, k, scale)


def successes(scores, truth):
    import numpy as np

    if scores.shape != truth.shape or len(scores) % 2 or not np.isfinite(scores).all():
        raise ValueError("Missing predictions")
    ok = []
    for sign in (1, -1):
        y = sign * truth
        if not np.all((y == 1).sum(axis=1) == 1):
            raise ValueError("Not a unique role")
        a = sign * scores
        ok.append(a[y == 1] > np.where(y == 1, -np.inf, a).max(axis=1))
    both = ok[0] & ok[1]
    pairs = set(map(int, np.flatnonzero(both.reshape(-1, 2).all(1))))
    return [int(ok[0].sum()), int(ok[1].sum()), int(both.sum())], pairs


def path(layer):
    if layer not in cap.LAYERS:
        raise ValueError("Wrong attention layer")
    return ROOT / f"layer-{layer}.npz"


def validate(cfg, data):
    if set(data) != set(map(str, cap.LAYERS)):
        raise ValueError("Incomplete layer scan")
    teacher = set(cfg["teacher"])
    for layer in cap.LAYERS:
        doc = data[str(layer)]
        if checksum(path(layer)) != doc["model"] or set(doc["rows"]) != set(METHODS):
            raise ValueError("Missing contrast")
        for h, l, n, pairs in doc["rows"].values():
            if (
                sorted(set(pairs)) != pairs
                or not set(pairs) <= set(range(72))
                or not 0 <= 2 * len(pairs) <= n <= min(h, l) <= max(h, l) <= 144
                or n > 72 + len(pairs)
                or h + l - n > 144
            ):
                raise ValueError("Invalid readout scores")
        if not teacher or not teacher <= set(range(72)):
            raise ValueError("Missing reference")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed token readouts")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run():
    import numpy as np

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    ids, ys, y = training(cfg)
    print("Training", len(y), sum(map(len, ys)), flush=True)
    truth = roles(TEST)
    if not np.array_equal(truth[::2], truth[1::2]) or not np.array_equal(
        truth[::4], -truth[2::4]
    ):
        raise ValueError("Changed role or polarity order")
    data = {}
    for layer in cap.LAYERS:
        x = [a for p in r.TRAIN for a in features(p, layer, ids[p])]
        scores, (v, k, scale) = predict(x, ys, y, features(TEST, layer, range(144)))
        np.savez(path(layer), value=v, key=k, scale=scale, **scores)
        rows = {}
        for method, s in scores.items():
            stats, pairs = successes(s, truth)
            rows[method] = [*stats, sorted(pairs)]
        data[str(layer)] = {"model": checksum(path(layer)), "rows": rows}
        print(layer, {k: [*v[:3], len(v[3])] for k, v in rows.items()}, flush=True)
    validate(cfg, data)
    if cfg != config():
        raise ValueError("Inputs changed")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})


if __name__ == "__main__":
    run()
