"""Replay a static write and isolate how its last-position effect propagates."""

import math
import subprocess
import sys
from pathlib import Path
from statistics import mean

import rule_card_live as live
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

w = live.w
trace = w.trace
BASE = w.BASE
ROOT = w.ROOT / "path"
ARMS = ("write4", "permuted4", "write8")
MODES = ("Unchanged", "Every position", "Last only", "At end")


def marker(k):
    if k not in ARMS:
        raise ValueError("Unknown adapter")
    return ROOT / (k + ".json")


def job(k):
    from campaign import Work

    return Work(
        "rule-card-path-" + k,
        marker(k),
        (*trace.job(BASE).command[:-2], "rule_card_path.py", k),
        tuple(live.marker("restored", panel) for panel in live.PANELS),
    )


def sources():
    return (*trace.sources()[:2], Path("rule_card_path.cpp").read_text())


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, src in zip(
        ("network_head.h", "network_body.h", "path.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(src)
    trace.b.v.t.build(ROOT / "path.cpp", ROOT / "replay")


def config(k):
    marker(k)
    return {
        "adapter": w.checked(k)[k]["sha256"],
        "model": w.config()["model"],
        "program": digest(sources()),
        "trace": digest(read(trace.marker(BASE))),
        "cases": digest(trace.cases()),
        "libs": trace.b.config()["libs"],
    }


def validate(rows, raw):
    if len(rows) != len(raw["top"]):
        raise ValueError("Missing prompts")
    for i, (values, token, length) in enumerate(
        zip(rows, raw["top"], raw["lengths"], strict=True)
    ):
        if (
            len(values) != 15
            or values[:2] != [i, length]
            or values[3] != token
            or not all(map(math.isfinite, values))
            or values[2] <= 0
        ):
            raise ValueError("Invalid baseline")
        for j in range(3, 15, 3):
            top, margin, gap = values[j : j + 3]
            if (
                int(top) != top
                or not 0 <= top < 131072
                or (margin > 0 and top != 19267)
                or (margin < 0 and top == 19267)
                or margin > gap + 1e-6
            ):
                raise ValueError("Inconsistent margin")


def checked(k):
    doc = read(marker(k))
    if config(k) != doc["config"] or digest(doc["rows"]) != doc["digest"]:
        raise ValueError("Changed diagnostic")
    validate(doc["rows"], read(trace.marker(BASE))["data"])
    return doc["rows"]


def run(k):
    cfg = config(k)
    raw = trace.checked(BASE)
    model = trace.t.study(BASE).path(BASE)
    if checksum(model) != cfg["model"]:
        raise ValueError("Unexpected deployment")
    build()
    prompts = trace.cases()
    payload = f"{len(prompts)}\n".encode() + b"".join(
        trace.b.v.request(pair) for pair in prompts
    )
    with marker(k).with_suffix(".log").open("wb") as log:
        proc = subprocess.run(
            [ROOT / "replay", model, w.path(k)],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    rows = [
        list(map(float, line.split())) for line in proc.stdout.decode().splitlines()
    ]
    validate(rows, raw)
    if checksum(model) != cfg["model"] or cfg != config(k):
        raise ValueError("Deployment changed")
    write(marker(k), {"config": cfg, "rows": rows, "digest": digest(rows)})
    checked(k)
    print("Verified", k, len(rows), "rollbacks")


def summarize(rows, mode):
    if not rows or len(rows) % 4 or not 0 <= mode < len(MODES):
        raise ValueError("Expected quartets")
    j = 3 + 3 * mode
    missing = [v for i, v in enumerate(rows) if i % 4 < 2]
    supplied = [v for i, v in enumerate(rows) if i % 4 >= 2]
    changes = [v[j + 2] - v[5] for v in rows]
    pairs = [
        changes[i] - changes[(i // 4) * 4 + 3 - i % 4]
        for i in range(len(rows))
        if i % 4 < 2
    ]
    return (
        len(missing),
        sum(v[j] == 19267 for v in missing),
        sum(v[j] == 19267 for v in supplied),
        mean(v[j + 1] for v in missing),
        mean(v[j + 2] - v[5] for v in missing),
        mean(pairs),
        sum(x > 0 for x in pairs),
    )


def report():
    lines = []
    for k in ARMS:
        if not marker(k).exists():
            continue
        rows = checked(k)
        panels = {**w.p.PANELS, "Outside fit": (96, trace.COUNT)}
        for name, (start, end) in panels.items():
            for index, mode in enumerate(MODES):
                n, good, extra, margin, shift, paired, positive = summarize(
                    rows[start:end], index
                )
                lines.append(
                    row(
                        k,
                        "Fit" if start == 0 else name,
                        mode,
                        n,
                        good,
                        extra,
                        f"{margin:+.3f}",
                        f"{shift:+.3f}",
                        f"{paired:+.3f}",
                        positive,
                    )
                )
    if not lines:
        return []
    return [
        "### What happened to the database signal in later blocks?",
        "",
        "The [path test](ACTIVATIONS.md#where-does-the-missing-card-write-go) measures the change in the final prompt position at original block 15 with the adapter active. Last only applies this change at that position alone. At end adds the same vector at the last block instead. Every position uses the actual adapter. Each prompt must recover the original logits after rollback. Fit reuses training prompts.",
        "",
        "Each pair has a missing card and a supplied card. Hits and extras count opening database tokens on the respective displays. Margin compares that token with the best alternative on missing displays. Shift measures the change in database minus web logits on those displays. Paired subtracts the corresponding shift with the card supplied. Positive counts pairs with a positive difference. These opening tokens still require the rest of the command.",
        "",
        "| File | Panel | Application | Pairs | Hits | Extras | Margin | Shift | Paired | Positive |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
