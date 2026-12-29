"""Set a range for activation strength using only the original, teacher-solved prompts."""

import math

import rule_stream_pack as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = p.ROOT / "range"
DONE = ROOT / "fit.json"


def job():
    from campaign import Work

    return Work("rule-energy", DONE, ("./torch-run", "rule_energy.py"), (p.DONE,))


def config():
    cfg = read(p.fit.DONE)["config"]
    train = cfg["train"]
    if (
        set(train) != set(p.r.TRAIN)
        or p.fit.TEST in train
        or sum(map(len, train.values())) != 128
    ):
        raise ValueError("Invalid threshold data")
    return {
        "version": 1,
        "file": p.checked()["sha256"],
        "train": train,
        "features": {panel: cfg["inputs"][panel] for panel in train},
    }


def energy(a):
    import numpy as np

    if a.ndim != 2 or a.shape[1] != 12 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Bad activation")
    return float(np.square(a - a.mean(0)).sum())


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Energy bounds changed")
    lo, hi = doc["data"]
    if not 0 < lo < hi < math.inf:
        raise ValueError("Bad energy range")
    return lo, hi


def run():
    import numpy as np

    cfg = config()
    w = (
        np.fromfile(p.PATH, dtype="<f4", offset=100)
        .reshape(3072, 13)[:, :12]
        .astype(np.float64)
    )
    scores = []
    for panel in p.r.TRAIN:
        if checksum(p.fit.cap.states(panel)) != cfg["features"][panel]:
            raise ValueError("Changed training positions")
        ids = [2 * i + j for i in cfg["train"][panel] for j in (0, 1)]
        scores.extend(energy(x @ w) for x in p.fit.features(panel, 5, ids))
    if len(scores) != 256 or cfg != config():
        raise ValueError("Changed calibration")
    data = [min(scores), max(scores)]
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified", len(scores), checked())


if __name__ == "__main__":
    run()
