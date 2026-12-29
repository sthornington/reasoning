"""Export only genuinely new sequence choices and verify the actual files without hooks."""

import math
import sys
from statistics import median

import rule_joint_fit as fit
import rule_keep14 as keep
import rule_sequence as seq
import rule_span_files as span
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = seq.ROOT / "exports"
DONE = ROOT / "models.json"
TEST = ROOT / "native.json"
ARMS = {"seq-" + m: 2 for m in seq.METHODS}
OTHER = {"low2": keep, "high2": keep, "open2": span, "span2": span, "joint2": fit}


def job(test=False):
    from campaign import Work

    if test:
        return Work(
            "rule-sequence-native",
            TEST,
            (*seq.job().command[:-1], "rule_sequence_files.py", "test"),
            (DONE,),
        )
    return Work(
        "rule-sequence-export",
        DONE,
        ("./torch-run", "rule_sequence_files.py"),
        (seq.SCAN, keep.DONE, span.DONE, fit.DONE),
    )


def path(k):
    if k in OTHER:
        return OTHER[k].path(k)
    if k not in ARMS:
        raise ValueError("Unknown selection")
    return ROOT / (k + ".gguf")


def resolve(winners, prior):
    if set(winners) != set(seq.METHODS):
        raise ValueError("Missing selection method")
    keys = {tuple(layout): k for k, layout in prior.items()}
    if len(keys) != len(prior):
        raise ValueError("Duplicate controls")
    result = {}
    for m in seq.METHODS:
        pair = tuple(winners[m])
        if pair not in seq.PAIRS:
            raise ValueError("Unmatched block pair")
        result[m] = keys.setdefault(pair, "seq-" + m)
    return result


def config():
    data = seq.checked()
    existing = {}
    for k, module in OTHER.items():
        cfg = read(module.DONE)
        if digest(cfg["files"]) != cfg["digest"]:
            raise ValueError("Changed control")
        existing[k] = (
            read(keep.SCORES)["data"]["choices"][k]["layout"]
            if module == keep
            else cfg["config"]["layouts"][k]
        )
    return {
        "version": 1,
        "scan": digest(data),
        "source": read(seq.SCAN)["config"]["source"],
        "winners": data["winners"],
        "names": resolve(data["winners"], existing),
    }


def validate(cfg, files):
    names = cfg["names"]
    if set(files) != set(names.values()) or len(
        {r["sha256"] for r in files.values()}
    ) != len(files):
        raise ValueError("Duplicate or missing exports")
    size = read(fit.DONE)["files"]["joint2"]["bytes"]
    for k, r in files.items():
        if r["bytes"] != size or r["parameters"] != fit.expected(2):
            raise ValueError("Inconsistent storage")
        if k in OTHER and r != read(OTHER[k].DONE)["files"][k]:
            raise ValueError("Changed reused file")


def records():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["files"]):
        raise ValueError("Unexpected manifest")
    validate(doc["config"], doc["files"])
    return doc


def checked(arm=None):
    files = records()["files"]
    for k in files if arm is None else (arm,):
        if (
            path(k).stat().st_size != files[k]["bytes"]
            or checksum(path(k)) != files[k]["sha256"]
        ):
            raise ValueError("Changed file")
    return {k: r for k, r in files.items() if k in ARMS}


def export():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    parent = seq.j.config()[2]
    if checksum(parent) != cfg["source"]:
        raise ValueError("Wrong parent")
    gg = fit.base.bit_tensors.library()
    q = gg.GGUFReader(str(parent))
    files = {}
    for m, k in cfg["names"].items():
        if k in files:
            continue
        layout = cfg["winners"][m]
        if k in OTHER:
            files[k] = OTHER[k].checked(k)[k]
        else:
            plan = fit.plan(q, layout)
            info = fit.base.write_model(gg, q, plan, {}, path(k), drop=2)
            files[k] = {**info, "parameters": fit.expected(2)}
        print("Verified", k, layout, files[k]["bytes"], flush=True)
    validate(cfg, files)
    if checksum(parent) != cfg["source"] or cfg != config():
        raise ValueError("Altered source")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()


def compare(rows, base, observed):
    seq.validate(rows, base)
    seq.validate(rows, observed)
    a = [p for group in base for p in group]
    b = [p for group in observed for p in group]
    points = list(zip(a, b, strict=True))
    return [
        len(points),
        sum(x[0] == y[0] for x, y in points),
        max(abs(x[1] - y[1]) for x, y in points),
        max(abs(x[2] - y[2]) for x, y in points),
    ]


def summary(panels, scan, cfg, data):
    rows = [*panels[0], *panels[1]]
    if set(data) != {"intact", *cfg["names"].values()}:
        raise ValueError("Missing comparison")
    expected = {"intact": scan["reference"]}
    for m, k in cfg["names"].items():
        key = seq.key_for(cfg["winners"][m])
        expected[k] = [entry for group in scan["rows"] for entry in group[key]]
    result = {}
    for k, (values, times) in data.items():
        if len(times) != len(rows) or not all(0 < ms < math.inf for ms in times):
            raise ValueError("Bad measurements")
        stats = compare(rows, expected[k], values)
        result[k] = [*stats, median(times)]
    return result


def tested():
    doc = read(TEST)
    if doc["export"] != digest(read(DONE)) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed native record")
    return summary(
        seq.inputs.checked(), seq.checked(), records()["config"], doc["data"]
    )


def test():
    cfg = records()["config"]
    _, panels, parent = seq.config()

    def verify():
        checked()
        if checksum(parent) != cfg["source"] or cfg != config():
            raise ValueError("Changed source")

    verify()
    seq.build()

    def replay(ref, times, query):
        data = {"intact": [ref, times]}
        for m, k in cfg["names"].items():
            if k not in data:
                data[k] = list(query(0, cfg["winners"][m], path(k)))
        return data

    data = seq.run_probe(parent, [[*panels[0], *panels[1]]], replay, native=True)
    verify()
    scores = summary(panels, seq.checked(), cfg, data)
    print("Native comparison", scores)
    write(TEST, {"export": digest(read(DONE)), "digest": digest(data), "data": data})
    if scores != tested():
        raise ValueError("Changed statistics")


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
    elif len(sys.argv) == 1:
        export()
    else:
        raise ValueError("Unknown operation")
