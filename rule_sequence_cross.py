"""Follow a source-specific reversal across four exports and changed wording."""

import sys

import rule_sequence_files as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s = f.seq
fit = f.fit
ROOT = s.ROOT / "cross"
DONE = ROOT / "files.json"
TEST = ROOT / "tested.json"
PAIRS = {
    "ask6-20": [6, 20],
    "open2": [6, 24],
    "ask21-20": [20, 21],
    "ask21-24": [21, 24],
}
ARMS = {k: 2 for k in PAIRS if k != "open2"}


def job(test=False):
    from campaign import Work

    if test:
        return Work(
            "rule-sequence-cross-test",
            TEST,
            (*s.job().command[:-1], "rule_sequence_cross.py", "test"),
            (DONE,),
        )
    return Work(
        "rule-sequence-cross",
        DONE,
        ("./torch-run", "rule_sequence_cross.py"),
        (f.TEST, f.span.TEST),
    )


def path(k):
    if k == "open2":
        return f.span.path(k)
    if k not in ARMS:
        raise ValueError("Unknown cut")
    return ROOT / (k + ".gguf")


def config():
    source = read(s.SCAN)
    orig = read(f.span.DONE)
    if (
        source["digest"] != digest(source["data"])
        or orig["digest"] != digest(orig["files"])
        or source["config"]["source"] != orig["config"]["source"]
        or orig["config"]["layouts"]["open2"] != PAIRS["open2"]
        or any(v in source["data"]["winners"].values() for v in PAIRS.values())
    ):
        raise ValueError("Wrong control or repeated pair")
    return {
        "source": orig["config"]["source"],
        "scan": source["digest"],
        "version": 1,
        "control": orig["files"]["open2"]["sha256"],
        "pairs": PAIRS,
    }


def validate(meta):
    control = read(f.span.DONE)["files"]["open2"]
    if (
        set(meta) != set(PAIRS)
        or meta["open2"] != control
        or len({v["sha256"] for v in meta.values()}) != 4
        or any(
            v["bytes"] != control["bytes"] or v["parameters"] != fit.expected(2)
            for v in meta.values()
        )
    ):
        raise ValueError("Unmatched cross")


def checked(arm=None):
    doc = read(DONE)
    meta = doc["files"]
    if doc["config"] != config() or doc["digest"] != digest(meta):
        raise ValueError("Changed export")
    validate(meta)
    for k in meta if arm is None else (arm,):
        if (
            path(k).stat().st_size != meta[k]["bytes"]
            or checksum(path(k)) != meta[k]["sha256"]
        ):
            raise ValueError("Altered deployment")
    return {k: meta[k] for k in ARMS}


def export():
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    parent = s.j.config()[2]
    if checksum(parent) != cfg["source"]:
        raise ValueError("Wrong intact file")
    gg = fit.base.bit_tensors.library()
    q = gg.GGUFReader(str(parent))
    files = {"open2": f.span.checked("open2")["open2"]}
    for k in ARMS:
        plan = fit.plan(q, PAIRS[k])
        info = fit.base.write_model(gg, q, plan, {}, path(k), drop=2)
        files[k] = {**info, "parameters": fit.expected(2)}
        print("Verified", k, files[k]["bytes"], flush=True)
    validate(files)
    if cfg != config() or checksum(parent) != cfg["source"]:
        raise ValueError("Source changed")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()


def stats(panels, scan, record):
    if set(record) != set(PAIRS):
        raise ValueError("Missing comparison")
    n = len(panels[0])
    result = {}
    for k, pair in PAIRS.items():
        expected = scan["rows"][0][s.key_for(pair)]
        values = record[k]
        s.validate(panels[1], values[n:])
        result[k] = f.compare(panels[0], expected, values[:n])
    return result


def tested():
    doc = read(TEST)
    if doc["export"] != digest(read(DONE)) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed predictions")
    stats(s.inputs.checked(), s.checked(), doc["data"])
    return doc["data"]


def test():
    cfg = config()
    scan = s.checked()
    _, panels, parent = s.config()

    def verify():
        checked()
        if cfg != config() or checksum(parent) != cfg["source"]:
            raise ValueError("Unexpected file")

    verify()
    s.build()

    def replay(reference, times, query):
        if reference != scan["reference"]:
            raise ValueError("Intact scores differ")
        return {k: query(0, v, path(k))[0] for k, v in PAIRS.items()}

    data = s.run_probe(parent, [[*panels[0], *panels[1]]], replay, native=True)
    verify()
    print("Native check", stats(panels, scan, data))
    write(TEST, {"export": digest(read(DONE)), "data": data, "digest": digest(data)})
    tested()


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
    elif len(sys.argv) == 1:
        export()
    else:
        raise ValueError("Unexpected operation")
