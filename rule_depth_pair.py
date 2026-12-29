"""Measure and repair the contrast hidden by the mean activation of a logic pair."""

import math

import rule_depth_fit as base
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t = base.t
ROOT = base.ROOT
DONE = ROOT / "difference.json"
SCALE = 8
ARMS = base.CONTRAST
COMPARE = ("repair", *ARMS)


def job():
    from campaign import Work

    return Work(
        "rule-depth-pair", DONE, ("./torch-run", "rule_depth_pair.py"), (base.DONE,)
    )


def config():
    cfg, rows = t.config()
    prior = read(base.DONE)
    if (
        cfg != read(t.DONE)["config"]
        or prior["config"] != base.config()
        or prior["digest"] != digest(prior["data"])
        or prior["data"]["start"] != 5
    ):
        raise ValueError("Unexpected depth experiment")
    train = t.r.b.a.teaching()
    pairs = []
    for name in t.r.TRAIN:
        prompts = t.r.PANELS[name].questions()
        for g in range(12):
            i = next(n for n in train[name] if n // 6 == g)
            if prompts[2 * i].answer == prompts[2 * i + 1].answer:
                raise ValueError("No changed answer")
            pairs.append((name, i))
    logic = [row for row in rows if row[0] == "logic"]
    if len(logic) != 2 * len(pairs) or len(pairs) != 24:
        raise ValueError("Incomplete calibration")
    for a, b in zip(logic[::2], logic[1::2], strict=True):
        if (
            a[1] != b[1]
            or a[4] != 1
            or b[4] != 1
            or a[3] != b[3]
            or sum(u != v for u, v in zip(a[2], b[2], strict=True)) != 2
            or a[2][-4:] != b[2][-4:]
        ):
            raise ValueError("Unmatched rule pair")
    return {
        "version": 1,
        "base": prior["digest"],
        "scale": SCALE,
        "pairs": digest(pairs),
        "source": prior["config"]["source"],
        "arms": list(ARMS),
    }


def difference(x):
    if len(x) == 0 or len(x) % 2:
        raise ValueError("Incomplete rule pair")
    return x[::2] - x[1::2]


def update(x, y, train, logic, sign):
    import numpy as np

    if sign not in (-1, 1) or (train & logic).sum() != 24:
        raise ValueError("Unmatched training set")
    dx = difference(x[train & logic])
    dy = difference(y[train & logic])
    return base.regress(
        np.vstack((x[train], SCALE * dx)), np.vstack((y[train], sign * SCALE * dy))
    )


def measure(actual, pred):
    import numpy as np

    if (
        pred.shape != actual.shape
        or not np.isfinite(pred).all()
        or not np.isfinite(actual).all()
    ):
        raise ValueError("Invalid prediction")
    u = actual.astype("f8")
    v = pred.astype("f8")
    du, dv = difference(u), difference(v)
    denom = np.linalg.norm(du)
    if denom == 0 or (np.linalg.norm(du, axis=1) == 0).any():
        raise ValueError("No contrast")
    gain = np.sum(du * dv) / denom**2
    return {
        "whole": float(np.linalg.norm(v - u) / np.linalg.norm(u)),
        "error": float(np.linalg.norm(dv - du) / denom),
        "gain": float(gain),
        "other": float(np.linalg.norm(dv - gain * du) / denom),
        "count": len(du),
        "better": int(
            (np.linalg.norm(dv - du, axis=1) < np.linalg.norm(du, axis=1)).sum()
        ),
    }


def validate(data):
    files = data["files"]
    if (
        set(files) != set(ARMS)
        or len({v["sha256"] for v in files.values()}) != 2
        or set(data["metrics"]) != set(COMPARE)
    ):
        raise ValueError("Missing control")
    for values in data["metrics"].values():
        if set(values) != set(base.SPLITS):
            raise ValueError("Missing split")
        for k, v in values.items():
            if (
                set(v) != {"whole", "error", "gain", "other", "count", "better"}
                or not all(map(math.isfinite, v.values()))
                or v["count"] != (12 if k == "fit" else 6)
                or not 0 <= v["better"] <= v["count"]
                or min(v["error"], v["other"], v["whole"]) < 0
                or not math.isclose(
                    v["error"] ** 2,
                    (1 - v["gain"]) ** 2 + v["other"] ** 2,
                    rel_tol=1e-6,
                    abs_tol=1e-9,
                )
            ):
                raise ValueError("Invalid error decomposition")


def checked():
    doc = read(DONE)
    data = doc["data"]
    if doc["config"] != config() or digest(data) != doc["digest"]:
        raise ValueError("Repair changed")
    validate(data)
    original = read(base.DONE)["data"]["files"]["repair"]
    for k, v in data["files"].items():
        if (
            v["bytes"] != original["bytes"]
            or base.path(k).stat().st_size != v["bytes"]
            or v["sha256"] == original["sha256"]
            or checksum(base.path(k)) != v["sha256"]
        ):
            raise ValueError("Unmatched file")
    return data


def run():
    cfg = config()
    parent = t.r.model.path("project")
    prior = read(base.DONE)["data"]["files"]["repair"]
    if (
        checksum(parent) != cfg["source"]
        or checksum(base.path("repair")) != prior["sha256"]
    ):
        raise ValueError("Wrong source")
    gg = base.bit_tensors.library()
    q = gg.GGUFReader(str(parent))
    name = "blk.5.ffn_down.weight"
    plan = base.directory(q, 5)

    def projection(reader):
        item = next(a for a in reader.tensors if a.name == name)
        if int(item.tensor_type) != base.packer.Q3:
            raise ValueError("Unexpected precision")
        return gg.dequantize(item.data.reshape(t.HIDDEN, -1), item.tensor_type)

    raw = projection(q)
    x, y, kinds, parts, out = base.arrays(read(t.DONE)["config"]["positions"], 0)
    logic = (kinds == "logic") & out
    files = {}
    metrics = {}
    for arm in COMPARE:
        if arm != "repair":
            correction = update(
                x, y, parts == "fit", logic, 1 if arm == "paired" else -1
            )
            packed = base.packer.pack(raw + correction)
            files[arm] = base.export(gg, q, plan, name, packed, arm)
            del correction
        new = projection(gg.GGUFReader(str(base.path(arm))))
        prediction = x[logic] @ (new - raw).T
        del new
        metrics[arm] = {}
        for split in base.SPLITS:
            mask = parts[logic] == split
            stats = measure(y[logic][mask], prediction[mask])
            if arm == "repair" and not math.isclose(
                stats["whole"],
                read(base.DONE)["data"]["metrics"]["5"]["repair"][split]["logic"],
                abs_tol=1e-5,
            ):
                raise ValueError("Original fit did not replay")
            metrics[arm][split] = stats
            print(arm, split, {k: round(v, 4) for k, v in stats.items()}, flush=True)
    data = {"files": files, "metrics": metrics}
    validate(data)
    if (
        cfg != config()
        or checksum(parent) != cfg["source"]
        or checksum(base.path("repair")) != prior["sha256"]
    ):
        raise ValueError("Source changed during fit")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
