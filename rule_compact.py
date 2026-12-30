"""Transfer the frozen High and answer-only refits to a physically narrower GGUF."""

import math

import rule_group_files as groups
import rule_pair_distill as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

SOURCE = groups.STUDIES[1]
PARENT = SOURCE.ARMS[2]
ROOT = SOURCE.ROOT / "compact"
DONE = ROOT / "fit.json"
ARMS = ("compact-high", "compact-answers")
reset = "compact-restored"
CONTROLS = {
    name: (PARENT, p.mix.WIDE, p.ARMS[i], ARMS[1 - i]) for i, name in enumerate(ARMS)
}
COST = ("model", "widths", "parameters", "bytes", "adapter")
SITES = {"high": [5, 10, 18, 20], "low": [3, 12, 13, 23]}


def job():
    from campaign import Work

    return Work(
        "rule-compact-refit",
        DONE,
        ("./torch-run", "rule_compact.py"),
        (SOURCE.DONE, p.DONE, p.anchor.DONE),
    )


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown compact refit")
    return ROOT / (arm + ".gguf")


def model(arm):
    path(arm)
    return SOURCE.model(PARENT)


def config():
    if PARENT != "group-small-paired" or read(p.DONE)["data"]["sites"] != SITES:
        raise ValueError("Changed source or residual sites")
    return {
        "version": 1,
        "parent": PARENT,
        "source": read(SOURCE.DONE)["digest"],
        "refit": read(p.DONE)["digest"],
        "training": p.config(),
        "sites": SITES,
        "arms": list(ARMS),
    }


def validate(data, base):
    if (base["parameters"], base["bytes"], base["adapter"]) != (
        2325347328,
        1382638976,
        985440,
    ):
        raise ValueError("Different compact deployment")
    if set(data["files"]) != set(ARMS) or data["sites"] != SITES:
        raise ValueError("Missing baseline or arm")
    p.validate_diagnostics(data["wide"])
    p.validate_diagnostics(data["start"])
    digests = {base["sha256"]}
    for arm in ARMS:
        v = data["files"][arm]
        if (
            any(v[k] != base[k] for k in COST)
            or v["sha256"] in digests
            or v["adapter"] != path(arm).stat().st_size
            or v["bytes"] != model(arm).stat().st_size + v["adapter"]
        ):
            raise ValueError("Changed size or duplicated weights")
        digests.add(v["sha256"])
        hist = v["losses"]
        if len(hist) != 32 or any(
            len(r) != 4
            or not all(-1e-5 <= x < math.inf for x in r)
            or not all(x <= 2.00001 for x in r[1::2])
            for r in hist
        ):
            raise ValueError("Invalid refit history")
        if arm == ARMS[1] and any(r[1::2] != [0, 0] for r in hist):
            raise ValueError("Answer-only control used direction targets")
        if hist[0][::2] != data["files"][ARMS[0]]["losses"][0][::2]:
            raise ValueError("Mismatched starting weights")
        if set(v["tests"]) != set(base["tests"]):
            raise ValueError("Missing split")
        for results in v["tests"].values():
            p.mix.validate(results)
        p.validate_diagnostics(v["diagnostic"])


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed compact fit")
    validate(data, SOURCE.records()["files"][PARENT])
    return data


def checked(file=None):
    data = records(file)
    if checksum(model(ARMS[0])) != data["files"][ARMS[0]]["model"] or any(
        checksum(path(k)) != r["sha256"] for k, r in data["files"].items()
    ):
        raise ValueError("Changed compact weights")
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    base = SOURCE.records()["files"][PARENT]
    p.records()
    p.anchor.checked()
    if checksum(SOURCE.path(PARENT)) != base["sha256"]:
        raise ValueError("Wrong compact adapter")
    gg, src, sha, engine = p.mix.load_model()
    initial = p.q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = p.fit_layout(
            gg,
            engine,
            base,
            SITES,
            SOURCE.path(PARENT),
            SOURCE.model(PARENT),
            path,
            ARMS,
            ("high", "answers"),
        )
    if (
        cfg != config()
        or checksum(src) != sha
        or p.q.m.base.fingerprint(engine.model) != initial
        or checksum(SOURCE.path(PARENT)) != base["sha256"]
    ):
        raise ValueError("Model or schedule changed")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified compact refits and rollback", flush=True)


if __name__ == "__main__":
    run()
