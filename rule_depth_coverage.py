"""Collect a balanced addition to the fitting set without changing the evaluation panels."""

import math
import os
import subprocess
import time

import rule_depth_trace as t
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = t.ROOT / "coverage"
DONE = ROOT / "trace.json"
STATES = ROOT / "trace.bin"
ARMS = {"longone": (0, 0), "mixedone": (1, 0), "longboth": (0, 1), "mixedboth": (1, 1)}


def job():
    from campaign import Work

    return Work(
        "rule-depth-coverage",
        DONE,
        (*t.job().command[:-1], "rule_depth_coverage.py"),
        (t.DONE,),
    )


def check_tool(a, b, change):
    before, n = a
    after, m = b
    if (
        m != n
        or len(before) != len(after)
        or sum(x != y for x, y in zip(before[:-n], after[:-m], strict=True)) != 2
        or sum(x != y for x, y in zip(before[-n:], after[-m:], strict=True))
        != int(change)
    ):
        raise ValueError("Unmatched action")


def config():
    prior, old = t.config()
    if prior != read(t.DONE)["config"]:
        raise ValueError("Different calibration")
    rows = []
    labels = []
    train = t.r.b.a.teaching()
    for panel in t.r.TRAIN:
        prompts = t.r.b.g.panel_prompts(t.r.PANELS[panel])
        for group in range(12):
            if group % 4 > 1:
                continue
            ids = [i for i in train[panel] if i // 6 == group]
            if len(ids) < 2:
                raise ValueError("Missing second demonstration")
            i = ids[1]
            labels.append([panel, i])
            for j in (2 * i, 2 * i + 1):
                brief, extended, _ = prompts[j]
                if brief[-4:] != extended[-4:] or not len(brief) < len(extended):
                    raise ValueError("Wrong instruction")
                for kind, seq in (("long", extended), ("mixed", brief)):
                    rows.append((kind, seq, t.sample(seq, 1), 1))
    demo = t.inputs.checked()
    for a in (64, 88, 112):
        for i in (0, 3, 12, 15):
            twin = demo[a + (i ^ 1)]
            check_tool(demo[a + i], twin, a == 112)
            seq, n = twin
            rows.append(("twin", seq, t.sample(seq, n), n))
    if (
        len(rows) != 60
        or len({tuple(row[1]) for row in rows} | {tuple(row[2]) for row in old}) != 148
    ):
        raise ValueError("Incomplete or repeated training set")
    return {
        "version": 1,
        "base": digest(prior),
        "source": prior["model"],
        "pairs": labels,
        "prompts": digest(rows),
        "positions": [[k, "fit", len(pos), n] for k, _, pos, n in rows],
    }, rows


def size(cfg):
    return t.size(cfg)


def checked():
    doc = read(DONE)
    data = doc["data"]
    cfg, _ = config()
    if (
        cfg != doc["config"]
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < math.inf
        or STATES.stat().st_size != size(cfg)
        or checksum(STATES) != data["states"]
    ):
        raise ValueError("Changed coverage")
    return data


def run():
    cfg, rows = config()
    source = t.r.model.path("project")
    if checksum(source) != cfg["source"]:
        raise ValueError("Changed source")
    exe = ROOT / "collect"
    t.r.test.t.build(t.CPP, exe)
    temp = STATES.with_suffix(".partial")
    payload = (
        str(len(rows))
        + "\n"
        + "".join(
            " ".join(map(str, (len(seq), *seq, len(pos), *pos))) + "\n"
            for _, seq, pos, _ in rows
        )
    )
    with DONE.with_suffix(".log").open("wb") as out:
        start = time.monotonic()
        p = subprocess.run(
            [str(exe), str(source), str(temp)],
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            input=payload.encode(),
            stdout=subprocess.PIPE,
            stderr=out,
        )
        elapsed = time.monotonic() - start
    if (
        p.stdout != b"verified 60\n"
        or temp.stat().st_size != size(cfg)
        or config()[0] != cfg
        or checksum(source) != cfg["source"]
    ):
        raise ValueError("Capture failed")
    temp.replace(STATES)
    data = {"states": checksum(STATES), "seconds": elapsed}
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print("Verified", len(rows), size(cfg) // (4 * t.STRIDE))


if __name__ == "__main__":
    run()
