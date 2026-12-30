"""Audit native logic corrections on closed evidence tasks and free reasoning."""

import sys

import dense_count_trial as trial
import dense_trial as t
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

fit, c = trial.fit, trial.c
d = t.d
ROOT = c.ROOT / "combined"
DONE = ROOT / "tools.json"
ZERO = "zero"
RESET = trial.RESET
TOOL = (ZERO, fit.BASE, fit.GAIN, RESET)
REASON = (fit.BASE, fit.GAIN, RESET)
MODES = {"tools": TOOL, "reserve": REASON}


def path(k):
    if k not in TOOL or k == RESET:
        raise ValueError(k)
    return ROOT / (k + ".gguf")


def specification():
    return {
        "version": 1,
        "fit": read(fit.DONE)["digest"],
        "rank": 8,
        "tools": t.trained.checked()["plain"]["sha256"],
    }


def stack(plain, extra, keys):
    """Zero-pad all sites to rank eight. Keep the product scaled by 8 / source rank."""
    import numpy as np

    result = {}
    if not set(plain) <= keys or not set(extra) <= keys:
        raise ValueError("Unexpected layers")
    for name in keys:
        if not name.endswith("ffn_down.weight.lora_a"):
            continue
        right = name[:-1] + "b"
        x = np.zeros((8, 8448), dtype="<f2")
        y = np.zeros((3072, 8), dtype="<f2")
        for start, source in ((0, plain), (4, extra)):
            if (right in source) != (name in source):
                raise ValueError("Incomplete projection")
            if name not in source:
                continue
            left, b = source[name], source[right]
            rank = len(left)
            if (
                rank not in ((4,) if start == 0 else (1, 2))
                or left.shape != (rank, 8448)
                or b.shape != (3072, rank)
                or left.dtype != "<f2"
                or b.dtype != "<f2"
            ):
                raise ValueError("Bad adapter shape")
            x[start : start + rank] = left
            y[:, start : start + rank] = b * (8 // rank)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Overflow")
        result[name], result[right] = x, y
    if set(result) != keys:
        raise ValueError("Unrecognized projection")
    return result


def records(file=DONE):
    doc = read(file)
    info = doc["files"]
    if (
        doc["config"] != specification()
        or doc["digest"] != digest(info)
        or set(info) != set(TOOL[:-1])
        or len({v["sha256"] for v in info.values()}) != 3
        or len({v["bytes"] for v in info.values()}) != 1
        or any(
            checksum(path(k)) != v["sha256"] or path(k).stat().st_size != v["bytes"]
            for k, v in info.items()
        )
    ):
        raise ValueError("Invalid search stacks")
    return info


def build():
    if DONE.exists():
        records()
        return
    import bit_tensors
    import rule_vote_rank as save

    cfg = specification()
    fit.records()
    gg = bit_tensors.library()
    ROOT.mkdir(parents=True, exist_ok=True)
    plain = t.trained.path("plain")
    if checksum(plain) != cfg["tools"]:
        raise ValueError("Changed search weights")
    tool = fit.load(gg, plain)
    layers = fit.load(gg, fit.path(fit.GAIN))
    keys = set(tool) | set(layers)
    if len(tool) != 32 or len(layers) not in (2, 4):
        raise ValueError("Unexpected number of sources")
    info = {}
    for k in TOOL[:-1]:
        correction = {} if k == ZERO else fit.load(gg, fit.path(k))
        mats = stack(tool, correction, keys)
        save.save_adapter(gg, path(k), mats, len(mats))
        info[k] = {
            "sha256": checksum(path(k)),
            "bytes": path(k).stat().st_size,
            "params": sum(v.size for v in mats.values()),
        }
    if cfg != specification() or checksum(plain) != cfg["tools"]:
        raise ValueError("Changed tools")
    fit.records()
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "files": info, "digest": digest(info)})
    records(tmp)
    tmp.replace(DONE)
    print("Verified equal rank files for tool use", len(keys) // 2, flush=True)


def marker(k, mode):
    if k not in MODES[mode]:
        raise ValueError(k)
    return ROOT / mode / (k + ".json")


def adapter(k, mode):
    if k == RESET:
        return t.trained.path("plain") if mode == "tools" else None
    return path(k) if mode == "tools" else fit.path(k)


def config(k, mode):
    marker(k, mode)
    cfg = t.config(d.PACKED, mode)
    if k == RESET:
        return cfg
    if mode == "tools":
        sha = records()[k]["sha256"]
    else:
        fit.records()
        sha = checksum(adapter(k, mode))
    return dict(cfg, role="count-" + mode + "-" + k, adapter=sha)


def checked(k, mode, file=None):
    doc = read(file or marker(k, mode))
    cfg = config(k, mode)
    score = t.groups(doc, cfg)
    if k == RESET:
        t.checked(d.PACKED, mode)
        if t.replay(doc, cfg["mode"]) != t.replay(
            read(t.marker(d.PACKED, mode)), cfg["mode"]
        ):
            raise ValueError("Different baseline after reset")
    return score


def run(k, mode):
    if marker(k, mode).exists():
        checked(k, mode)
        return
    t.evaluate(
        k, mode, d.model(d.PACKED), marker(k, mode), adapter(k, mode), config, checked
    )


def jobs(mode):
    from campaign import Work

    prev = t.marker(d.PACKED, mode)
    if mode == "tools":
        yield Work(
            "count-stack",
            DONE,
            ("./torch-run", "dense_count_tools.py", "build"),
            (prev, t.trained.DONE, fit.DONE),
        )
        prev = DONE
    for k in MODES[mode]:
        yield Work(
            "count-" + mode + "-" + k,
            marker(k, mode),
            (*d.job().command[:-2], "dense_count_tools.py", k, mode),
            (prev, fit.DONE),
        )
        prev = marker(k, mode)


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    else:
        run(*sys.argv[1:])
