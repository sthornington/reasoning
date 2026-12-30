"""Replay compact student choices, independently scoring the two transferred operations."""

import math
import sys
from pathlib import Path

import dense_bridge_fit as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

src, small = fit.src, fit.small
n = small.n
BASE, MEAN, RESET = "original", "mean", "reopen"
ORDER = (BASE, fit.PAD, fit.COUNT, fit.TRUTH, fit.BOTH, MEAN, fit.SHUFFLE, RESET)


def marker(k):
    if k not in ORDER:
        raise ValueError(k)
    return fit.ROOT / (k + ".json")


def file(k):
    marker(k)
    if k in (BASE, RESET):
        return small.adapter(small.OUTCOME)
    return fit.path(fit.PAD if k == MEAN else k)


def config(k):
    data = fit.checked()
    return {
        "source": checksum(Path(__file__)),
        "fit": read(fit.DONE)["digest"],
        "model": n.config()["model"],
        "adapter": checksum(file(k)),
        "case": digest(small.paired.inputs()),
        "prompts": digest([s for _, s, _ in src.count.examples()]),
        "key": k,
        "yes": data["yes"] if k == MEAN else 0.0,
        "counts": data["counts"] if k == MEAN else [0.0] * 5,
    }


def adjust(row, offsets):
    length, token, scores = row
    if len(scores) != 11 or len(offsets) != 5:
        raise ValueError("Different vocabulary")
    return [
        length,
        token,
        [
            *scores[:2],
            *(u + v for u, v in zip(scores[2:7], offsets, strict=True)),
            *scores[7:],
        ],
    ]


def packets(stage, items, raw):
    if (
        not 0 < raw["seconds"] < math.inf
        or raw["prompts"] != digest(items)
        or len(items) != len(set(items))
        or len(raw["rows"]) != len(items)
    ):
        raise ValueError("Bad " + stage + " packet")
    return dict(zip(items, raw["rows"], strict=True))


def act(cfg, engine):
    def step(stage, ps):
        if stage == "judge":
            items = src.prompts()[:315] + ps
        elif stage == "count":
            items = [s for _, s, _ in src.count.examples()]
        else:
            items = ps
        data = engine(stage, items)
        by_name = packets(stage, items, data)
        rows = [by_name[p] for p in ps]
        if stage == "count":
            rows = [adjust(row, cfg["counts"]) for row in rows]
        return {"prompts": digest(ps), "seconds": data["seconds"], "rows": rows}

    return src.wide.r.act(small.paired.inputs(), step, cfg["yes"])


def predictions(cfg, data):
    js = data["judge"]["rows"][:315]
    yes = [s[0] + cfg["yes"] >= s[1] for _, _, s in js]
    cs = [adjust(row, cfg["counts"])[2][2:7] for row in data["count"]["rows"]]
    return yes, [max(range(5), key=s.__getitem__) for s in cs]


def verified(k, file_path=None):
    d = read(file_path or marker(k))
    data = d["data"]
    cfg = config(k)
    if (
        d["config"] != cfg
        or digest(data) != d["digest"]
        or set(data) != set(src.wide.r.STAGES)
    ):
        raise ValueError("Changed trial")
    results = act(cfg, lambda stage, ps: data[stage])
    if k in (RESET, MEAN):
        other = BASE if k == RESET else fit.PAD
        ref = read(marker(other))
        if ref["config"] != config(other) or digest(ref["data"]) != ref["digest"]:
            raise ValueError("Invalid comparison")
        for stage in src.wide.r.STAGES[: 3 if k == RESET else 2]:
            if data[stage]["rows"] != ref["data"][stage]["rows"]:
                raise ValueError("Replay mismatch")
    if k == BASE:
        earlier = read(small.marker(small.OUTCOME))["data"]
        if (
            results != small.checked(small.OUTCOME)
            or data["judge"]["rows"][315:] != earlier["judge"]["rows"]
            or data["choose"]["rows"] != earlier["choose"]["rows"]
            or data["judge"]["rows"][:315] + data["count"]["rows"][:16]
            != src.checked()["rows"]
        ):
            raise ValueError("Native reference changed")
    return results, predictions(cfg, data)


def checked(k):
    return verified(k)[0]


def run(k):
    dest = marker(k)
    if dest.exists():
        checked(k)
        return
    cfg = config(k)
    if checksum(n.MODEL) != cfg["model"]:
        raise ValueError("Wrong base")
    data = {}

    def engine(stage, ps):
        print(k, stage, len(ps), flush=True)
        data[stage] = n.run(ps, "bridge-" + k + "-" + stage, file(k))
        return data[stage]

    act(cfg, engine)
    if cfg != config(k) or checksum(n.MODEL) != cfg["model"]:
        raise ValueError("Checkpoint changed")
    tmp = dest.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    verified(k, tmp)
    tmp.replace(dest)
    print("Verified", k, flush=True)


def jobs():
    from campaign import Work

    yield fit.job()
    prev = fit.DONE
    for k in ORDER:
        yield Work(
            "bridge-" + k,
            marker(k),
            (*n.job().command[:-1], "dense_bridge_trial.py", k),
            (prev, src.DONE),
        )
        prev = marker(k)


if __name__ == "__main__":
    run(sys.argv[1])
