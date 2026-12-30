"""Diagnose fit and generalization on the discovery structures alone."""

from pathlib import Path

import dense_five_fit as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

DONE = f.ROOT / "cross.json"
PENALTIES = (1.0, 0.01, 0.0001, 0.000001, 0.00000001)
FEATURES = ("protected", "original", "residual")


def split():
    rows = f.a.t.rows(f.a.t.TRAIN)
    labels = [(x.need, y.need) for x, y in zip(rows[::4], rows[2::4], strict=True)]
    folds = [
        tuple(i for i, x in enumerate(labels) if x == v) for v in sorted(set(labels))
    ]
    if len(folds) != 6 or any(len(x) != 8 for x in folds):
        raise ValueError("Different training split")
    return folds


def config():
    return {
        "version": 1,
        "source": checksum(Path(__file__)),
        "fit": f.config(),
        "folds": digest(split()),
        "penalties": list(PENALTIES),
    }


def accuracy(values, labels):
    hit = values.argmax(axis=1) == labels
    changed = labels.reshape(-1, 2, 4)
    diff = changed[:, 0] != changed[:, 1]
    pairs = hit.reshape(-1, 2, 4).all(axis=1)
    return [
        int(hit.sum()),
        int(hit.reshape(-1, 4).all(axis=1).sum()),
        int(pairs[diff].sum()),
        int(diff.sum()),
    ]


def screen(kernel, scores, targets, folds):
    import numpy as np

    labels = targets.argmax(axis=1)
    n = len(labels)
    baseline = np.zeros_like(scores)
    results = {str(lam): np.zeros_like(scores) for lam in PENALTIES}
    features = {str(lam): np.zeros_like(scores) for lam in PENALTIES}
    fit_counts = {str(lam): 0 for lam in PENALTIES}
    used = np.zeros(n, dtype=int)
    for fold in folds:
        mask = np.isin(np.arange(n) // 32, fold)
        used += mask
        train = np.flatnonzero(~mask)
        idx = np.flatnonzero(mask)
        g = kernel[np.ix_(train, train)]
        scale = np.diag(g).mean()
        if not scale > 0:
            raise ValueError("Missing features")
        eig, basis = np.linalg.eigh(g / scale)
        cross = (kernel[np.ix_(idx, train)] / scale) @ basis
        delta = targets[train] - scores[train]
        baseline[idx] = scores[idx] + delta.mean(axis=0)
        rhs = basis.T @ np.hstack((delta, targets[train]))
        for lam in PENALTIES:
            k = str(lam)
            beta = rhs / (eig[:, None] + lam)
            predict = cross @ beta
            results[k][idx] = scores[idx] + predict[:, :5]
            features[k][idx] = predict[:, 5:]
            train_y = scores[train] + basis @ (eig[:, None] * beta[:, :5])
            fit_counts[k] += int(np.sum(train_y.argmax(axis=1) == labels[train]))
    if not (used == 1).all():
        raise ValueError("Non-exclusive folds")
    return {
        "plain": accuracy(scores, labels),
        "prior": accuracy(baseline, labels),
        "results": {
            k: {
                "fit": fit_counts[k],
                "delta": accuracy(result, labels),
                "readout": accuracy(features[k], labels),
            }
            for k, result in results.items()
        },
    }


def analysis():
    import numpy as np

    import bit_tensors

    cfg = config()
    f.base.f.checked(f.a.d.PACKED)
    data, teacher = f.src.checked()
    model = f.a.t.model(f.a.t.BASE)
    if checksum(model) != cfg["fit"]["probe"]["probe"]["model"]:
        raise ValueError("Wrong student")
    gg = bit_tensors.library()
    tables = {v.name: v for v in gg.GGUFReader(str(model)).tensors}
    history = np.memmap(
        f.base.f.binary(f.a.d.PACKED),
        dtype="<f4",
        mode="r",
        shape=(768, f.base.f.native.STRIDE // 4),
    )
    guards = f.base.hidden(
        gg, tables, 25, history[:512, 25 * 6144 : 25 * 6144 + 3072]
    ).astype("d")
    q = np.linalg.qr(guards.T, mode="reduced")[0]
    states = np.memmap(
        f.src.TRACE, dtype="<f4", mode="r", shape=(len(teacher), f.src.STRIDE)
    )
    residual = states[:, 8448:].astype("d")
    scale = np.sqrt(np.mean(residual * residual, axis=1, keepdims=True) + 1.0e-5)
    x = states[:, :8448].astype("d") / scale
    output = {}
    target = f.center(np.array(teacher))
    scores = f.center(np.array([s[2:7] for _, _, s in data["student"]["rows"]]))
    for key, z in zip(FEATURES, (x - (x @ q) @ q.T, x, residual / scale), strict=True):
        output[key] = screen(z @ z.T, scores, target, split())
        print(
            key,
            output[key]["plain"][0],
            output[key]["prior"][0],
            [
                (r["fit"], r["delta"][0], r["readout"][0])
                for r in output[key]["results"].values()
            ],
            flush=True,
        )
    if cfg != config():
        raise ValueError("Changed training inputs")
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": output, "digest": digest(output)})
    checked(tmp)
    tmp.replace(DONE)


def checked(file=DONE):
    doc = read(file)
    data = doc["data"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data) != set(FEATURES)
    ):
        raise ValueError("Unverified count screen")
    return data


if __name__ == "__main__":
    if DONE.exists():
        checked()
    else:
        analysis()
