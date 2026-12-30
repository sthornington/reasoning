"""Replicate the activation protection comparison at 1.38 GB, including exports."""

import rule_compact as compact
import rule_math_guard as g
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = compact.ROOT / "guard"
DONE = ROOT / "trial.json"
PARENT = compact.ARMS[0]
ARM = {name: name.replace("math-", "compact-") for name in g.ARMS}
ARMS = tuple(ARM.values())
reset = "compact-math-restored"
CONTROLS = {
    new: (PARENT, g.mix.WIDE, old, *(a for a in ARMS if a != new))
    for old, new in ARM.items()
}


def job():
    from campaign import Work

    return Work(
        "rule-compact-guard",
        DONE,
        ("./torch-run", "rule_compact_math.py"),
        (compact.DONE, g.DONE),
    )


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown compact intervention")
    return ROOT / (arm + ".gguf")


def model(arm):
    path(arm)
    return compact.model(PARENT)


def config():
    return {
        "version": 1,
        "parent": PARENT,
        "source": read(compact.DONE)["digest"],
        "original": read(g.DONE)["digest"],
        "protocol": g.config(),
        "mapping": ARM,
    }


def export_file(name):
    return path(ARM[name])


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if (
        doc["config"] != config()
        or digest(data) != doc["digest"]
        or set(data["files"]) != set(ARMS)
    ):
        raise ValueError("Changed arithmetic replication")
    base = compact.records()["files"][PARENT]
    ref = {**data, "files": {k: data["files"][v] for k, v in ARM.items()}}
    g.validate(ref, base, adapter_file=export_file, model_file=lambda k: model(ARM[k]))
    if data["wide"] != read(g.DONE)["data"]["wide"]:
        raise ValueError("The same wider teacher did not reproduce its arithmetic")
    return data


def checked(file=None):
    data = records(file)
    if checksum(model(ARMS[0])) != data["files"][ARMS[0]]["model"] or any(
        checksum(path(k)) != r["sha256"] for k, r in data["files"].items()
    ):
        raise ValueError("Changed compact arithmetic files")
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    base = compact.checked()["files"][PARENT]
    g.records()
    gg, src, sha, engine = g.mix.load_model()
    initial = g.q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = g.fit_layout(
            engine, gg, base, compact.path(PARENT), compact.model(PARENT), export_file
        )
    data["files"] = {ARM[k]: record for k, record in data["files"].items()}
    if (
        cfg != config()
        or checksum(src) != sha
        or g.q.m.base.fingerprint(engine.model) != initial
        or checksum(compact.path(PARENT)) != base["sha256"]
    ):
        raise ValueError("Changed model or arithmetic targets")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified narrower arithmetic copies and both rollbacks", flush=True)


if __name__ == "__main__":
    run()
