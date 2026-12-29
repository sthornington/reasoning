"""Factorial check of the two cuts that first broke tool use."""

import rule_joint_fit as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = fit.ROOT
DONE = ROOT / "singles.json"
LAYOUTS = {"repeat": [], "minus19": [19], "minus14": [14]}
ARMS = {k: len(v) for k, v in LAYOUTS.items()}


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unregistered ablation")
    return fit.j.wide.config()[2] if arm == "repeat" else ROOT / (arm + ".gguf")


def config():
    prior = fit.config()
    if sorted(LAYOUTS["minus19"] + LAYOUTS["minus14"]) != prior["layouts"]["joint2"]:
        raise ValueError("Changed joint removal")
    return {"source": prior["source"], "layouts": LAYOUTS, "version": 1}


def job():
    from campaign import Work

    return Work(
        "rule-joint-isolate",
        DONE,
        ("./torch-run", "rule_joint_isolate.py"),
        (fit.DONE,),
    )


def checked(arm=None):
    doc = read(DONE)
    cfg = config()
    files = doc["files"]
    if (
        cfg != doc["config"]
        or digest(files) != doc["digest"]
        or set(files) != set(ARMS)
        or files["repeat"]["sha256"] != cfg["source"]
        or len({v["sha256"] for v in files.values()}) != 3
    ):
        raise ValueError("Changed single removals")
    for k in ARMS if arm is None else (arm,):
        file = path(k)
        if (
            file.stat().st_size != files[k]["bytes"]
            or checksum(file) != files[k]["sha256"]
            or files[k]["parameters"] != fit.expected(ARMS[k])
        ):
            raise ValueError("Deployment changed")
    return files


def run():
    cfg = config()
    parent = path("repeat")
    if checksum(parent) != cfg["source"]:
        raise ValueError("Changed intact file")
    gg = fit.base.bit_tensors.library()
    q = gg.GGUFReader(str(parent))
    files = {
        "repeat": {
            "sha256": cfg["source"],
            "bytes": parent.stat().st_size,
            "parameters": fit.TOTAL,
        }
    }
    for k in ("minus19", "minus14"):
        plan = fit.plan(q, LAYOUTS[k])
        files[k] = {
            **fit.base.write_model(gg, q, plan, {}, path(k), drop=1),
            "parameters": fit.expected(1),
        }
    if cfg != config() or checksum(parent) != cfg["source"]:
        raise ValueError("Changed input")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()
    print("Verified", len(files))


if __name__ == "__main__":
    run()
