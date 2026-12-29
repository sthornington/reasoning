"""Choose equally sized depth reductions by causal effect and fold local corrections."""

import math
from functools import lru_cache
from itertools import combinations, groupby
from statistics import mean

import rule_depth_fit as base
import rule_gaps as gaps
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t = gaps.t
ROOT = gaps.ROOT
DONE = ROOT / "files.json"
ARMS = gaps.ARMS
WIDE = frozenset((8, 11, 14, 17, 20, 22, 23, 24))
LABELS = ("least", "most")


def job():
    from campaign import Work

    return Work(
        "rule-gaps-fit",
        DONE,
        ("./torch-run", "rule_gaps_fit.py"),
        (gaps.DONE, base.DONE),
    )


def windows(layout):
    for _, it in groupby(enumerate(layout), key=lambda pair: pair[1] - pair[0]):
        block = [x for _, x in it]
        yield block[0], block[-1]


@lru_cache(maxsize=1)
def candidates():
    plans = {}
    for layout in combinations(range(6, 25), 10):
        if len(WIDE.intersection(layout)) != 3:
            continue
        ws = tuple(windows(layout))
        if len(ws) == 7 and all(b - a <= 1 for a, b in ws):
            plans[layout] = tuple(gaps.WINDOWS.index(w) for w in ws)
    if len(plans) != 877:
        raise ValueError("Unexpected layout count")
    return plans


def effects(rows, measurements, part):
    labels = [(kind, split) for kind, split, *_ in rows if split != "fit"]
    subset = [
        (kind, e)
        for (kind, split), e in zip(labels, measurements, strict=True)
        if split == part
    ]
    result = {}
    for k in base.KINDS:
        panel = [p for kind, p in subset if kind == k]
        vals = [mean(row[i][1] for row in panel) for i in range(len(gaps.WINDOWS))]
        scale = mean(vals)
        if not 0 < scale < math.inf:
            raise ValueError("Missing signal")
        result[k] = [
            (kl / scale, kl, sum(row[i][0] for row in panel), len(panel))
            for i, kl in enumerate(vals)
        ]
    return result


def ranking(scores):
    cost = [mean(v[i][0] for v in scores.values()) for i in range(len(gaps.WINDOWS))]
    return sorted(
        (sum(cost[i] for i in idx), layout) for layout, idx in candidates().items()
    )


def choose(rows, measurements):
    stats = {part: effects(rows, measurements, part) for part in ("select", "check")}
    ranks = {part: ranking(v) for part, v in stats.items()}
    choices = {}
    for label, j in zip(LABELS, (0, -1), strict=True):
        layout = ranks["select"][j][1]
        rec = choices[label] = {"blocks": list(layout)}
        for part, ordered in ranks.items():
            rank = next(i for i, (_, key) in enumerate(ordered) if key == layout)
            details = {}
            for kind, values in stats[part].items():
                chosen = [values[i] for i in candidates()[layout]]
                details[kind] = {
                    "nats": mean(r[1] for r in chosen),
                    "flips": sum(r[2] for r in chosen),
                    "n": sum(r[3] for r in chosen),
                }
            rec[part] = {"rank": rank + 1, "cost": ordered[rank][0], "details": details}
    return choices


def config():
    src = gaps.checked()
    old = read(base.DONE)
    cfg, rows = gaps.config()
    if (
        old["config"]["source"] != cfg["model"]
        or old["digest"] != digest(old["data"])
        or old["data"]["start"] != 5
    ):
        raise ValueError("Unexpected size control")
    return {
        "version": 1,
        "record": digest(src),
        "source": cfg["model"],
        "bytes": old["data"]["files"]["cut"]["bytes"],
        "ridge": base.RIDGE,
        "library": checksum(base.packer.o.LIB),
        "choices": choose(rows, src["effects"]),
    }


def arrays(flat, counts, window):
    import numpy as np

    if window not in gaps.WINDOWS:
        raise ValueError("Bad bypass")
    a, b = window
    cursor = 0
    xs, ys = [], []
    for n in counts:
        stride = n * (t.WIDTH + t.HIDDEN)
        before = cursor + (a - 1 - 5) * stride
        after = cursor + (b - 5) * stride
        xs.append(flat[before : before + n * t.WIDTH].reshape(n, t.WIDTH))

        def residual(offset, n=n, stride=stride):
            return flat[offset + n * t.WIDTH : offset + stride].reshape(n, t.HIDDEN)

        ys.append(residual(after) - residual(before))
        cursor += n * gaps.STRIDE
    if len(flat) != cursor:
        raise ValueError("Changed feature count")
    return np.vstack(xs), np.vstack(ys)


def correction(gg, w, x, y):
    import numpy as np

    if int(w.tensor_type) != base.packer.Q3:
        raise ValueError("Unexpected precision")

    def decode(data):
        return gg.dequantize(data.reshape(t.HIDDEN, -1), w.tensor_type)

    orig = decode(w.data)
    update = base.regress(x, y)
    raw = base.packer.pack(np.ascontiguousarray(orig + update))
    error = float(np.linalg.norm(y - x @ (decode(raw) - orig).T) / np.linalg.norm(y))
    if not 0 <= error < math.inf:
        raise ValueError("Invalid calibration error")
    return raw, error


def validate(cfg, data):
    files = data["files"]
    if (
        set(files) != set(ARMS)
        or any(rec["bytes"] != cfg["bytes"] for rec in files.values())
        or len({rec["sha256"] for rec in files.values()}) != len(ARMS)
        or data["positions"] != 1023
        or set(data["errors"]) != set(LABELS)
    ):
        raise ValueError("Incomplete model set")
    for label, errors in data["errors"].items():
        layout = tuple(cfg["choices"][label]["blocks"])
        if (
            layout not in candidates()
            or set(errors) != {f"{a}-{b}" for a, b in windows(layout)}
            or not all(0 <= v < math.inf for v in errors.values())
        ):
            raise ValueError("Unexpected projection")


def checked():
    doc = read(DONE)
    cfg = config()
    data = doc["data"]
    if cfg != doc["config"] or digest(data) != doc["digest"]:
        raise ValueError("Changed distributed repair")
    validate(cfg, data)
    for k, rec in data["files"].items():
        path = base.path(k)
        if path.stat().st_size != cfg["bytes"] or checksum(path) != rec["sha256"]:
            raise ValueError("Changed export")
    return data


def run():
    import numpy as np

    cfg = config()
    source = t.r.model.path("project")
    if checksum(source) != cfg["source"]:
        raise ValueError("Parent file changed")
    gg = base.bit_tensors.library()
    q = gg.GGUFReader(str(source))
    flat = np.memmap(gaps.STATES, dtype="<f4", mode="r")
    counts = [
        n for _, part, n, _ in read(t.DONE)["config"]["positions"] if part == "fit"
    ]
    files, errors, cache = {}, {}, {}
    for label in LABELS:
        layout = tuple(cfg["choices"][label]["blocks"])
        plan = base.directory(q, layout)
        if plan[2] != cfg["bytes"]:
            raise ValueError("Unequal storage")
        edits = {}
        errors[label] = {}
        for a, b in windows(layout):
            old = f"blk.{a - 1}.ffn_down.weight"
            name = base.keep_name(old, layout)
            w = plan[1][name]
            if w.name != old or name in edits:
                raise ValueError("Invalid repair site")
            if (a, b) not in cache:
                cache[a, b] = correction(gg, w, *arrays(flat, counts, (a, b)))
            edits[name], errors[label][f"{a}-{b}"] = cache[a, b]
            print("Fitted", label, a, b, flush=True)
        if len(edits) != 7:
            raise ValueError("Missing projection")
        for suffix, changes in (("", {}), ("fit", edits)):
            arm = label + suffix
            files[arm] = base.write_model(gg, q, plan, changes, base.path(arm))
    if cfg != config() or checksum(source) != cfg["source"]:
        raise ValueError("Changed calibration")
    data = {"files": files, "positions": sum(counts), "errors": errors}
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print("Verified", len(files), cfg["bytes"])


if __name__ == "__main__":
    run()
