"""Cross-width replication on the exact paired inputs and controller."""

import sys
from pathlib import Path

import dense_alias_trial as paired
import dense_narrow_fit as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

n = fit.n
BASE, COUNT, BIASES, RESET = paired.BASE, paired.COUNT, paired.BIASES, paired.RESET
OUTCOME, SHUFFLE = fit.ARMS
BONUS = paired.fit.BONUS
ORDER = (BASE, OUTCOME, SHUFFLE, BONUS, COUNT, BIASES, RESET)


def marker(k):
    if k not in ORDER:
        raise ValueError("Unregistered logic trial")
    return n.ROOT / "alias" / (k + ".json")


def adapter(k):
    marker(k)
    if k in (OUTCOME, BONUS):
        return fit.path(OUTCOME)
    return fit.path(SHUFFLE) if k == SHUFFLE else None


def config(k):
    offsets = fit.checked()
    data = fit.records()
    file = adapter(k)
    return {
        "version": 1,
        "source": checksum(Path(__file__)),
        "controller": checksum(Path("dense_alias_trial.py")),
        "case": digest(paired.inputs()),
        "probe": n.config(),
        "key": k,
        "adapter": checksum(file) if file else None,
        "yes": data["offset"] if k == BIASES else 0.0,
        "two": offsets["bias"] if k in (BONUS, COUNT, BIASES) else 0.0,
    }


def checked(k, file=None):
    doc = read(file or marker(k))
    data = doc["data"]
    cfg = config(k)
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or set(data) != set(paired.r.STAGES)
    ):
        raise ValueError("Changed compact test")
    results = paired.act(cfg, lambda name, ps: data[name])
    if k in (BONUS, COUNT, BIASES, RESET):
        baseline = OUTCOME if k == BONUS else BASE
        ref = read(marker(baseline))
        if ref["config"] != config(baseline) or digest(ref["data"]) != ref["digest"]:
            raise ValueError("Changed reference")
        for name in paired.r.STAGES[: (3 if k == RESET else 1 if k == BIASES else 2)]:
            if ref["data"][name]["rows"] != data[name]["rows"]:
                raise ValueError("Inconsistent reference scores")
    return results


def run(k):
    file = marker(k)
    if file.exists():
        checked(k)
        return
    file.parent.mkdir(exist_ok=True)
    cfg = config(k)
    if checksum(n.MODEL) != cfg["probe"]["model"]:
        raise ValueError("Invalid compact file")
    data = {}

    def engine(name, ps):
        print(k, name, len(ps), flush=True)
        data[name] = n.run(ps, k + "-" + name, adapter(k))
        return data[name]

    paired.act(cfg, engine)
    if cfg != config(k) or checksum(n.MODEL) != cfg["probe"]["model"]:
        raise ValueError("Changed deployment")
    tmp = file.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, tmp)
    tmp.replace(file)
    print("Verified", k, len(paired.inputs()), "compact decisions", flush=True)


def jobs():
    from campaign import Work

    yield from fit.jobs()
    prev = paired.marker(paired.RESET)
    for k in ORDER:
        yield Work(
            "narrow-alias-" + k,
            marker(k),
            (*n.a.d.job().command[:-2], "dense_narrow_trial.py", k),
            (prev, fit.BIAS, paired.s.SEAL),
        )
        prev = marker(k)


if __name__ == "__main__":
    run(sys.argv[1])
