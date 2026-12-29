"""Protect the essential block while matching the previous file and parameter budgets."""

import time

import rule_joint_fit as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

j = fit.j
ROOT = j.ROOT / "keep14"
SCORES = ROOT / "scores.json"
DONE = ROOT / "files.json"
DEPTHS = (2, 4, 8)
ARMS = {name + str(n): n for n in DEPTHS for name in ("low", "high")}


def scan_job():
    import rule_joint_trial as trial
    from campaign import Work

    return Work(
        "rule-keep14-scan",
        SCORES,
        (*j.job().command[:-1], "rule_keep14.py"),
        (fit.DONE, *(trial.marker(k, "direct") for k in trial.parts.ARMS)),
    )


def job():
    from campaign import Work

    return Work(
        "rule-keep14-export",
        DONE,
        ("./torch-run", "rule_keep14.py", "export"),
        (SCORES,),
    )


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown replacement")
    return ROOT / (arm + ".gguf")


def options(old):
    if 14 not in old:
        raise ValueError("No protected block")
    candidates = {
        k: sorted([i for i in old if i != 14] + [k])
        for k in sorted(j.f.WIDE - set(old))
    }
    if len(candidates) < 2:
        raise ValueError("Unmatched budget")
    return candidates


def config():
    old = fit.config()
    return {
        "version": 1,
        "record": digest(old),
        "source": old["source"],
        "original": {str(n): old["layouts"]["joint" + str(n)] for n in DEPTHS},
    }


def experiment(cfg, groups, measure):
    selected = {}
    probes = {}
    check = {}
    for n in DEPTHS:
        choices = options(cfg["original"][str(n)])
        readings = {str(k): measure(0, layout) for k, layout in choices.items()}
        probes[str(n)] = readings
        rank = sorted(choices, key=lambda k: (j.cost(groups[0], readings[str(k)]), k))
        for kind, key in (("low", rank[0]), ("high", rank[-1])):
            selected[kind + str(n)] = {"block": key, "layout": choices[key]}
    for arm, choice in selected.items():
        data = measure(1, choice["layout"])
        j.cost(groups[1], data)
        check[arm] = data
    return {"selection": probes, "choices": selected, "check": check}


def verify(cfg, groups, trial, data):
    def replay(part, layout):
        n = len(layout)
        delta = set(layout) - set(cfg["original"][str(n)])
        (k,) = delta
        if part:
            arm = next(
                name for name, v in data["choices"].items() if v["layout"] == layout
            )
            return data["check"][arm]
        results = data["selection"][str(n)][str(k)]
        if n == 2 and trial["records"][0][str(j.mask(layout))] != results:
            raise ValueError("Different two-block measurement")
        return results

    if experiment(cfg, groups, replay) != data:
        raise ValueError("Changed ranking")


def scan():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    _, groups, parent = j.config()
    trial = j.checked()
    if checksum(parent) != cfg["source"]:
        raise ValueError("Changed parent")
    j.build()

    def evaluate(fn, source):
        if source != trial["source"]:
            raise ValueError("Changed reference")
        return experiment(cfg, groups, fn)

    start = time.monotonic()
    data = j.interact(parent, groups, evaluate, logs=ROOT)
    verify(cfg, groups, trial, data)
    if cfg != config() or checksum(parent) != cfg["source"]:
        raise ValueError("Changed model")
    write(SCORES, {"config": cfg, "digest": digest(data), "data": data})
    print("Verified", data["choices"], round(time.monotonic() - start, 2))


def scores():
    doc = read(SCORES)
    cfg = config()
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Altered experiment")
    verify(cfg, j.config()[1], j.checked(), doc["data"])
    return doc["data"]


def validate(old, files):
    if set(files) != set(ARMS) or len({v["sha256"] for v in files.values()}) != len(
        ARMS
    ):
        raise ValueError("Missing layout")
    for k, n in ARMS.items():
        a = files[k]
        b = old["joint" + str(n)]
        if (
            a["bytes"] != b["bytes"]
            or a["parameters"] != b["parameters"]
            or a["sha256"] == b["sha256"]
        ):
            raise ValueError("Unmatched deployment")


def export():
    data = scores()
    old = read(fit.DONE)["files"]
    parent = j.config()[2]
    source = read(SCORES)["config"]["source"]
    if checksum(parent) != source:
        raise ValueError("Wrong source")
    gg = fit.base.bit_tensors.library()
    q = gg.GGUFReader(str(parent))
    files = {}
    for arm, n in ARMS.items():
        plan = fit.plan(q, data["choices"][arm]["layout"])
        info = fit.base.write_model(gg, q, plan, {}, path(arm), drop=n)
        files[arm] = {**info, "parameters": fit.expected(n)}
        print("Verified", arm, info["bytes"], flush=True)
    if checksum(parent) != source or data != scores():
        raise ValueError("Changed export")
    validate(old, files)
    write(DONE, {"source": digest(data), "files": files, "digest": digest(files)})
    checked()


def checked(arm=None):
    doc = read(DONE)
    files = doc["files"]
    if doc["source"] != digest(scores()) or digest(files) != doc["digest"]:
        raise ValueError("Invalid provenance")
    validate(read(fit.DONE)["files"], files)
    for k in ARMS if arm is None else (arm,):
        if (
            path(k).stat().st_size != files[k]["bytes"]
            or checksum(path(k)) != files[k]["sha256"]
        ):
            raise ValueError("Changed model")
    return files


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        scan()
    elif sys.argv[1:] == ["export"]:
        export()
    else:
        raise ValueError("Unknown task")
