"""Remove equal numbers of attention and FFN sublayers while preserving execution order."""

import math
import subprocess
import sys
from itertools import product
from pathlib import Path
from statistics import median

import rule_eleven as e
import rule_joint_replay as replay
import rule_keep14 as keep
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

j = replay.j
fit = replay.fit
ROOT = e.ROOT / "substeps"
SCAN = ROOT / "scan.json"
DONE = ROOT / "files.json"
TEST = ROOT / "native.json"
ARMS = {"offset" + str(n): n for n in (1, 2, 4, 8)}
BASE = {"offset1": "omit11", "offset2": "span2", "offset4": "low4", "offset8": "low8"}


def job(stage):
    import rule_joint_trial as t
    from campaign import Work

    if stage == "scan":
        return Work(
            "rule-substeps-scan",
            SCAN,
            (*j.job().command[:-1], "rule_substeps.py", stage),
            (keep.DONE, e.cube.TEST, *(t.marker(k, "direct") for k in e.ARMS)),
        )
    if stage == "export":
        return Work(
            "rule-substeps-export",
            DONE,
            ("./torch-run", "rule_substeps.py", stage),
            (SCAN,),
        )
    if stage == "test":
        return Work(
            "rule-substeps-test",
            TEST,
            (*j.job().command[:-1], "rule_substeps.py", stage),
            (DONE, replay.DONE),
        )
    raise ValueError("Unknown stage")


def path(k):
    if k not in ARMS:
        raise ValueError("Invalid offset")
    return ROOT / (k + ".gguf")


def sources():
    return (*j.sources()[:2], Path("rule_substeps.cpp").read_text())


def mask(layout):
    att, ff = layout
    if (
        len(att) != len(ff)
        or not 1 <= len(att) <= 8
        or any(type(i) is not int or i > 24 or i == 14 for i in (*att, *ff))
        or min(att) < 6
        or min(ff) < 5
        or any(list(q) != sorted(set(q)) for q in layout)
    ):
        raise ValueError("Illegal cuts")
    retained = [2 * i + b for i in range(26) for b in (0, 1) if i not in layout[b]]
    if any(v % 2 != idx % 2 for idx, v in enumerate(retained)):
        raise ValueError("Out-of-order sublayers")
    return sum(1 << (2 * i + b) for b, ids in enumerate(layout) for i in ids)


def candidates(k, att):
    if len(att) != ARMS[k]:
        raise ValueError("Mismatched file size")
    candidates = [[att, att]]
    if ARMS[k] <= 2:
        if att != e.cube.CELLS[BASE[k]]:
            raise ValueError("Different first comparison")
        candidates.append([att, [*att[:-1], 10]])
    else:
        runs = []
        for i in att:
            if not runs or runs[-1][-1] + 1 != i:
                runs.append([])
            runs[-1].append(i)
        for offsets in product((0, 1), repeat=len(runs)):
            ff = [
                i - step
                for block, step in zip(runs, offsets, strict=True)
                for i in block
            ]
            if ff != att and 14 not in ff:
                candidates.append([att, ff])
    if len(candidates) < 2 or len({mask(z) for z in candidates}) != len(candidates):
        raise ValueError("Missing alternate layouts")
    return candidates


def config():
    ctrl, groups, parent = j.config()
    reference = keep.scores()
    att = {
        k: e.cube.CELLS[BASE[k]] if n <= 2 else reference["choices"][BASE[k]]["layout"]
        for k, n in ARMS.items()
    }
    cfg = {
        "version": 1,
        "code": digest(sources()),
        "source": ctrl["source"],
        "panel": digest(ctrl),
        "attention": att,
    }
    return cfg, groups, parent


def experiment(cfg, groups, evaluate):
    rows = [{}, {}]
    winners = {}

    def query(i, pair):
        key = str(mask(pair))
        if key not in rows[i]:
            rows[i][key] = evaluate(i, pair)
        return j.cost(groups[i], rows[i][key])

    for k, att in cfg["attention"].items():
        options = candidates(k, att)
        query(0, options[0])
        winners[k] = min(options[1:], key=lambda q: (query(0, q), q[1]))
    # No check observations have entered the search.
    for k, (att, ff) in winners.items():
        query(1, [att, att])
        query(1, [att, ff])
    return {"winners": winners, "rows": rows}


def results():
    cfg, groups, _ = config()
    doc = read(SCAN)
    data = doc["data"]

    def fetch(i, layout):
        return data["rows"][i][str(mask(layout))]

    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or data != experiment(cfg, groups, fetch)
    ):
        raise ValueError("Changed selection")
    return data


def scan():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, groups, parent = config()
    if checksum(parent) != cfg["source"]:
        raise ValueError("Unexpected intact model")
    for name, src in zip(
        ("network_head.h", "network_body.h", "steps.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(src)
    exe = ROOT / "evaluate"
    j.g.t.r.test.t.build(ROOT / "steps.cpp", exe)

    def collect(evaluate, source):
        if source != j.checked()["source"]:
            raise ValueError("Changed baseline")
        return experiment(cfg, groups, evaluate)

    data = j.interact(parent, groups, collect, logs=ROOT, executable=exe, encode=mask)
    if cfg != config()[0] or checksum(parent) != cfg["source"]:
        raise ValueError("Changed trial")
    write(SCAN, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified", results()["winners"], flush=True)


def rename(name, layout):
    mask(layout)
    if name in ("token_embd.weight", "output_norm.weight"):
        return name
    block, _index, suffix = name.split(".", 2)
    if block != "blk" or not suffix.startswith(("attn_", "ffn_")):
        raise ValueError("Unexpected tensor")
    return fit.base.renumber(name, layout[int(suffix.startswith("ffn_"))])


def export_config():
    return {
        "version": 1,
        "layouts": results()["winners"],
        "source": read(SCAN)["config"]["source"],
        "selection": digest(read(SCAN)),
    }


def reference(k):
    module = {1: e.cube, 2: e.cube.files, 4: keep, 8: keep}[ARMS[k]]
    record = read(module.DONE)
    if record["digest"] != digest(record["files"]):
        raise ValueError("Changed comparison")
    return record["files"][BASE[k]]


def validate(meta):
    if set(meta) != set(ARMS):
        raise ValueError("Missing file")
    for k, rec in meta.items():
        ref = reference(k)
        if (
            rec["parameters"] != fit.expected(ARMS[k])
            or rec["bytes"] != ref["bytes"]
            or rec["parameters"] != ref["parameters"]
            or rec["sha256"] == ref["sha256"]
        ):
            raise ValueError("Unmatched storage")


def checked(arm=None):
    doc = read(DONE)
    files = doc["files"]
    if doc["config"] != export_config() or doc["digest"] != digest(files):
        raise ValueError("Changed sublayers")
    validate(files)
    for k in ARMS if arm is None else (arm,):
        if (
            path(k).stat().st_size != files[k]["bytes"]
            or checksum(path(k)) != files[k]["sha256"]
        ):
            raise ValueError("Corrupt export")
    return files


def export():
    cfg = export_config()
    parent = e.cube.path("repeat")
    if checksum(parent) != cfg["source"]:
        raise ValueError("Unexpected source")
    gg = fit.base.bit_tensors.library()
    q = gg.GGUFReader(str(parent))
    files = {}
    for k, n in ARMS.items():
        layout = cfg["layouts"][k]
        total = fit.expected(n)
        plan = fit.base.directory_plan(
            q, lambda name, removals=layout: rename(name, removals), n, total
        )
        files[k] = {
            **fit.base.write_model(gg, q, plan, {}, path(k), drop=n),
            "parameters": total,
        }
        print("Verified", k, files[k]["bytes"], flush=True)
    validate(files)
    if cfg != export_config() or checksum(parent) != cfg["source"]:
        raise ValueError("Changed parent")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()


def test_config():
    return {
        "version": 1,
        "export": digest(read(DONE)),
        "native": digest(replay.sources()),
        "binary": checksum(replay.EXE),
    }


def stats(data):
    scan = results()
    if set(data) != {"intact", *ARMS}:
        raise ValueError("Missing comparison")
    summary = {}
    for k, v in data.items():
        times = v["ms"]
        scores = v["measurements"]
        if (
            len(times) != 44
            or len(scores) != 44
            or any(len(t) != 3 or not all(0 < u < math.inf for u in t) for t in times)
            or any(
                type(a) is not int or not 0 <= a < 131072 or not 0 <= b < math.inf
                for a, b in scores
            )
        ):
            raise ValueError("Invalid native records")
        if k == "intact":
            expected = [[z, 0.0] for group in j.checked()["source"] for z in group]
        else:
            key = str(mask(scan["winners"][k]))
            expected = [sample for group in scan["rows"] for sample in group[key]]
        matches = sum(a == b for (a, _), (b, _) in zip(scores, expected, strict=True))
        diff = max(abs(a - b) for (_, a), (_, b) in zip(scores, expected, strict=True))
        summary[k] = (matches, diff, median(map(median, times)))
    return summary


def tested():
    doc = read(TEST)
    if doc["config"] != test_config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed verification")
    return stats(doc["data"])


def test():
    cfg = test_config()
    control, groups, parent = config()

    def verify():
        checked()
        if checksum(parent) != control["source"] or cfg != test_config():
            raise ValueError("Deployment changed")

    verify()
    specs = [(0, parent), *((n, path(k)) for k, n in ARMS.items())]
    with (ROOT / "native.log").open("w") as log:
        proc = subprocess.run(
            [replay.EXE, "gpu"],
            input=replay.payload(groups, specs),
            text=True,
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    data = replay.parse(proc.stdout, 44, ("intact", *ARMS))
    verify()
    stats(data)
    write(TEST, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified", tested())


if __name__ == "__main__":
    {"scan": scan, "export": export, "test": test}[sys.argv[1]]()
