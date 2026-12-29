"""Physically remove blocks and independently measure all three positions without hooks."""

import math
import subprocess
import sys
from statistics import median

import rule_span as s
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

fit = s.fit
ARMS = s.ARMS
ROOT = s.ROOT / "models"
DONE = ROOT / "files.json"
TEST = ROOT / "test.json"


def job(test=False):
    from campaign import Work

    if test:
        return Work(
            "rule-span-test",
            TEST,
            (*s.j.job().command[:-1], "rule_span_files.py", "test"),
            (DONE,),
        )
    return Work(
        "rule-span-export", DONE, ("./torch-run", "rule_span_files.py"), (s.SCAN,)
    )


def path(k):
    if k not in ARMS:
        raise ValueError("Not a span model")
    return ROOT / (k + ".gguf")


def config():
    scan = s.checked()
    return {
        "version": 1,
        "source": read(s.SCAN)["config"]["source"],
        "scan": digest(scan),
        "layouts": s.layouts(scan["history"]),
    }


def validate(layouts, files):
    if set(layouts) != set(ARMS) or set(files) != set(ARMS):
        raise ValueError("Missing stage")
    for k, n in ARMS.items():
        rec = files[k]
        layout = layouts[k]
        if (
            sorted(set(layout)) != layout
            or len(layout) != n
            or not set(layout) <= set(s.BLOCKS)
            or len(set(layout) & s.j.f.WIDE) != sum(s.WIDER[:n])
            or rec["parameters"] != fit.expected(n)
            or not 0 < rec["bytes"] < fit.PARENT_BYTES
        ):
            raise ValueError("Wrong physical reduction")
        for m in ARMS:
            if (rec["bytes"] == files[m]["bytes"]) != (ARMS[m] == n) or (
                rec["sha256"] == files[m]["sha256"]
            ) != (layout == layouts[m]):
                raise ValueError("Different deployment cost or unexpected duplicate")


def checked(arm=None):
    doc = read(DONE)
    cfg = config()
    files = doc["files"]
    if doc["config"] != cfg or doc["digest"] != digest(files):
        raise ValueError("Changed span manifest")
    validate(cfg["layouts"], files)
    for k in ARMS if arm is None else (arm,):
        if (
            path(k).stat().st_size != files[k]["bytes"]
            or checksum(path(k)) != files[k]["sha256"]
        ):
            raise ValueError("Span file changed")
    return files


def export():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    model = s.j.config()[2]
    if checksum(model) != cfg["source"]:
        raise ValueError("Unexpected student")
    gg = fit.base.bit_tensors.library()
    q = gg.GGUFReader(str(model))
    files = {}
    for k, n in ARMS.items():
        plan = fit.plan(q, cfg["layouts"][k])
        info = fit.base.write_model(gg, q, plan, {}, path(k), drop=n)
        files[k] = {**info, "parameters": fit.expected(n)}
        print("Exported", k, files[k]["bytes"], flush=True)
    validate(cfg["layouts"], files)
    if cfg != config() or checksum(model) != cfg["source"]:
        raise ValueError("Original changed")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()


def test_config():
    return {
        "version": 1,
        "files": digest(read(DONE)),
        "native": digest(s.sources(True)),
        "runtime": s.config()[0]["control"],
        "order": list(ARMS),
    }


def stats(scan, observed):
    out = {}
    layouts = s.layouts(scan["history"])
    if set(observed) != {"intact", *ARMS}:
        raise ValueError("Unexpected replays")
    for k, item in observed.items():
        if k == "intact":
            expected = [[v, 0.0] for group in scan["source"][3:] for v in group]
        else:
            key = str(s.j.mask(layouts[k]))
            expected = [v for rows in scan["records"][3:] for v in rows[key]]
        actual = item["measurements"]
        times = item["ms"]
        if (
            len(expected) != 58
            or len(times) != 58
            or any(len(v) != 3 or not all(0 < t < math.inf for t in v) for v in times)
        ):
            raise ValueError("Incomplete native replay")
        pairs = list(zip(expected, actual, strict=True))
        if any(
            type(t) is not int or not 0 <= t < 131072 or not 0 <= kl < math.inf
            for t, kl in actual
        ):
            raise ValueError("Invalid replay")
        hits = sum(p[0] == q[0] for p, q in pairs)
        drift = max(abs(p[1] - q[1]) for p, q in pairs)
        if k == "intact" and (hits != 58 or drift):
            raise ValueError("Unexpected intact replay")
        out[k] = (hits, drift, median(map(median, times)))
    return out


def results():
    doc = read(TEST)
    if doc["config"] != test_config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed native replay")
    return stats(s.checked(), doc["data"])


def test():
    cfg = test_config()
    checked()
    control, panels, model = s.config()
    if checksum(model) != control["source"]:
        raise ValueError("Wrong source")
    exe = s.build(True)
    files = [(0, model)] + [(n, path(k)) for k, n in ARMS.items()]
    with (ROOT / "native.log").open("w") as log:
        proc = subprocess.run(
            [exe, "gpu"],
            input=s.replay.payload(panels[3:], files),
            text=True,
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    data = s.replay.parse(proc.stdout, 58, ("intact", *ARMS))
    stats(s.checked(), data)
    checked()
    if cfg != test_config() or checksum(model) != control["source"]:
        raise ValueError("Changed deployments")
    write(TEST, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified independent replays", results())


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
    elif len(sys.argv) == 1:
        export()
    else:
        raise ValueError("Unknown operation")
