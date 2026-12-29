"""Measure timing and paired source choice at a block whose removal stopped calls."""

import math
import subprocess
import sys
from pathlib import Path
from statistics import mean

import rule_band as b
import rule_eleven as e
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = e.ROOT / "timing"
BRANCHES = ("attention", "feed")
ACTIONS = ("all", "earlier", "last", "threshold")
TOKENS = (19267, 1488, 57445, 14089)
COUNT = 96


def folder(parent):
    e.layer(parent)
    return ROOT / parent


def marker(parent):
    return folder(parent) / "scores.json"


def job(parent):
    from campaign import Work

    return Work(
        "rule-eleven-time-" + parent,
        marker(parent),
        (*b.job().command[:-1], "rule_eleven_time.py", parent),
        (e.DONE, b.SCAN),
    )


def cases():
    train, held = b.training()
    rows = []
    # One wording per split. Wording 1 appears only in held.
    for group, width, j in ((train, 8, 0), (held, 16, 8)):
        for i in range(12):
            rows.extend(group[width * i + j : width * i + j + 4])
    if len(rows) != COUNT or len({q[1] for q in rows}) != COUNT:
        raise ValueError("Incomplete display test")
    for i in range(0, COUNT, 8):
        labels = [q[2] for q in rows[i : i + 8]]
        if (
            labels[:3] != [0, 0, 1]
            or labels[4:7] != [0, 0, 1]
            or {labels[3], labels[7]} != {2, 3}
        ):
            raise ValueError("Unmatched threshold reversal")
    return rows


def sources():
    return (*b.x.chain.t.sources()[:2], Path("rule_eleven_time.cpp").read_text())


def config(k):
    return {
        "version": 1,
        "parent": k,
        "source": digest(read(e.DONE)),
        "cases": digest(cases()),
        "code": digest(sources()),
        "tokens": list(TOKENS),
        "libs": b.config()["libs"],
    }


def parse(text):
    lines = iter(text.splitlines())

    def value():
        token, *raw = next(lines, "").split()
        return [int(token), *map(float, raw)]

    result = {"base": [value() for _ in range(COUNT)]}
    for idx, branch in enumerate(BRANCHES):
        arms = {k: [] for k in ACTIONS}
        for i in range(COUNT):
            for k in ACTIONS:
                arms[k].append(value())
        arms["exchange"] = [value() for i in range(COUNT)]
        if next(lines, None) != f"RESTORED {idx}":
            raise ValueError("Missing rollback")
        result[branch] = arms
    for idx, branch in enumerate(BRANCHES):
        tag, number, equal, hits, diff = next(lines, "").split()
        if tag != "PHYSICAL" or int(number) != idx:
            raise ValueError("Unverified deployment")
        result[branch]["physical"] = [int(equal), int(hits), float(diff)]
    if next(lines, None) is not None:
        raise ValueError("Extra rows")
    validate(result)
    return result


def validate(data):
    def valid(rows):
        return len(rows) == COUNT and all(
            len(v) == 5
            and type(v[0]) is int
            and 0 <= v[0] < 131072
            and all(math.isfinite(x) for x in v[1:])
            for v in rows
        )

    if set(data) != {"base", *BRANCHES} or not valid(data["base"]):
        raise ValueError("Invalid baseline")
    for k in BRANCHES:
        arms = data[k]
        equal, hits, diff = arms["physical"]
        if (
            set(arms) != {*ACTIONS, "exchange", "physical"}
            or not 0 <= equal <= hits <= COUNT
            or not 0 <= diff < math.inf
            or (diff == 0) != (equal == COUNT)
            or not all(valid(arms[m]) for m in (*ACTIONS, "exchange"))
        ):
            raise ValueError("Inconsistent intervention")


def counts(rows, labels):
    pairs = list(zip(rows, labels, strict=True))
    return (
        sum(v[0] in TOKENS[:2] for v, i in pairs if i < 2),
        sum(v[0] in TOKENS[:2] for v, i in pairs if i >= 2),
        sum(v[0] == TOKENS[i] for v, i in pairs),
    )


def exchange(arms, original, labels, offset, tool):
    if tool not in (0, 1) or offset not in (0, 48):
        raise ValueError("Invalid subset")
    outputs = []
    for start in range(offset, offset + 48, 4):
        target = start + 2 * tool
        reading = start + 3
        if labels[target] != tool or labels[reading] < 2:
            raise ValueError("Bad condition")
        for j, (place, sign) in enumerate(((reading, 1), (target, -1))):
            donor = arms["exchange"][target + j]
            base = original[place]
            control = arms["threshold"][place]

            def delta(row, comp, chosen=tool, baseline=base, direction=sign):
                return direction * (
                    (row[chosen + 1] - row[comp + 1])
                    - (baseline[chosen + 1] - baseline[comp + 1])
                )

            outputs.append(
                [
                    delta(row, competitor)
                    for competitor in (1 - tool, labels[reading])
                    for row in (donor, control)
                ]
            )
    return [mean(col) for col in zip(*outputs, strict=True)]


def checked(k):
    doc = read(marker(k))
    if config(k) != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Altered probe")
    validate(doc["data"])
    return doc["data"]


def run(k):
    out = folder(k)
    out.mkdir(exist_ok=True, parents=True)
    cfg = config(k)
    parent = e.cube.path(k)
    names = [k + "-" + s + "11" for s in BRANCHES]

    def verify():
        for name in names:
            e.checked(name)
        if checksum(parent) != e.config()["sources"][k]["sha256"] or cfg != config(k):
            raise ValueError("Unexpected input")

    verify()
    for name, src in zip(
        ("network_head.h", "network_body.h", "probe.cpp"), sources(), strict=True
    ):
        (out / name).write_text(src)
    exe = out / "probe"
    b.v.t.build(out / "probe.cpp", exe)
    payload = b"".join(b.v.request(v[:2]) for v in cases())
    with (out / "probe.log").open("wb") as log:
        proc = subprocess.run(
            [exe, parent, str(len(e.cube.CELLS[k])), *(e.path(name) for name in names)],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    data = parse(proc.stdout.decode())
    verify()
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    data = checked(k)
    print("Verified", k, *(data[m]["physical"] for m in BRANCHES))


if __name__ == "__main__":
    run(sys.argv[1])
