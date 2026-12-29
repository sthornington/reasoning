"""Pack the exact block-five fit into a tiny unlabelled projection for native replay."""

import rule_seventh as new
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = new.ROOT
trial = new.trial
fit = trial.fit
r = trial.r
PATH = ROOT / "projection.bin"
DONE = ROOT / "projection.json"
COEFFICIENTS = 3072 * 13 + 1
SIZE = 4 * (COEFFICIENTS + 24)


def job():
    from campaign import Work

    return Work(
        "rule-stream-pack",
        DONE,
        ("./torch-run", "rule_stream_pack.py"),
        (trial.DONE, fit.DONE),
    )


def config():
    data = read(fit.DONE)
    if (
        digest(data["data"]) != data["digest"]
        or checksum(fit.path(5)) != data["data"]["5"]["model"]
    ):
        raise ValueError("Unknown learned projections")
    cfg = read(r.marker("Fifth"))["config"]
    return {
        "version": 1,
        "probe": digest(data),
        "site": 5,
        "rows": cfg["rows"],
        "model": cfg["model"],
        "coefficients": COEFFICIENTS,
        "bytes": SIZE,
    }


def checked():
    doc = read(DONE)
    if (
        doc["config"] != config()
        or doc["digest"] != digest(doc["data"])
        or PATH.stat().st_size != SIZE
        or checksum(PATH) != doc["data"]["sha256"]
    ):
        raise ValueError("Changed local projection")
    return doc["data"]


def encode(ids, v, k, scale):
    import numpy as np

    if (
        v.shape != (3072, 12)
        or k.shape != (3072,)
        or not 0 < scale
        or len(ids) != 24
        or sorted(set(ids)) != ids
        or not 0 <= min(ids) <= max(ids) < 4864
    ):
        raise ValueError("Bad stream geometry")
    values = np.concatenate([[float(scale)], np.column_stack([v, k]).ravel()]).astype(
        "<f4"
    )
    if not np.isfinite(values).all() or not values[0] > 0:
        raise ValueError("Invalid cast")
    return np.array(ids, dtype="<i4").tobytes() + values.tobytes()


def run():
    import numpy as np

    cfg = config()
    with np.load(fit.path(5), allow_pickle=False) as z:
        payload = encode(cfg["rows"], z["value"], z["key"], z["scale"])
    ROOT.mkdir(parents=True, exist_ok=True)
    PATH.write_bytes(payload)
    if PATH.read_bytes() != payload or cfg != config() or len(payload) != SIZE:
        raise ValueError("Packed projection changed")
    data = {"sha256": checksum(PATH)}
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print("Verified", SIZE, "bytes")


if __name__ == "__main__":
    run()
