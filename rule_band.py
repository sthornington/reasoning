"""Measure changes to opening logits after exact packed FFN column replacements."""

import math
import random
import subprocess
from pathlib import Path

import rule_chain_mix as x
import verb_style
import verb_switch as v
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = x.ROOT / "groups"
PROGRAM = Path("rule_band.cpp")
EXE = ROOT / "scan"
SCAN = ROOT / "rank.json"
BASE, DONOR = "cross010", "cross110"
WIDTH, GROUPS, UNIT = 3072, 33, 110
SIZE = WIDTH * GROUPS * UNIT
FULL = (1 << GROUPS) - 1
SINGLES = tuple(1 << j for j in range(GROUPS))
ORDER = (0, *SINGLES, FULL)
TAKE = 11
SEED = 97151
WORDS = ("FACT", "WEB", "YES", "NO")
ARMS = {k: 4 for k in ("centered12", "loss12", "reverse12", "random12")}


def job():
    import card_order_fit as cards
    import rule_joint_year as year
    from campaign import Work

    return Work(
        "rule-band-scan",
        SCAN,
        (*x.chain.t.job().command[:-1], "rule_band.py"),
        (
            x.DONE,
            year.marker(BASE),
            year.marker(DONOR),
            v.t.DONE,
            cards.e.marker("teacher", "deliberating"),
        ),
    )


def training():
    import card_order_fit as cards
    import rule_joint_year as y

    sources = set(cards.e.task.TOPICS)
    others = [y.trial.c.g.t.task.book, y.trial.c.g.book, y.other.season.b.load()]
    if len(sources) != 12 or any(
        sources.intersection(other.TOPICS) for other in others
    ):
        raise ValueError("Shared lesson topics")
    panels = []
    for part, group in enumerate(verb_style.lessons()):
        rows = []
        for case in range(12):
            for style in (0, 2) if part == 0 else (0, 2, 1, 3):
                for state in range(4):
                    r = group[case * 16 + state * 4 + style]
                    label = WORDS.index(r["gold"].split()[0])
                    if min(2, label) != (0, 0, 1, 2)[state]:
                        raise ValueError("Unmatched teacher action")
                    rows.append((r["system"], r["user"], label))
        panels.append(rows)
    if (
        list(map(len, panels)) != [96, 192]
        or len({r[1] for part in panels for r in part}) != 288
    ):
        raise ValueError("Missing actions")
    return panels


def config():
    doc = read(x.DONE)
    if doc["config"] != x.config() or doc["digest"] != digest(doc["files"]):
        raise ValueError("Changed endpoints")
    return {
        "version": 1,
        "sources": {k: doc["files"][k] for k in (BASE, DONOR)},
        "code": [checksum(p) for p in (PROGRAM, v.t.CPP)],
        "libs": [
            checksum(v.t.BIN / f)
            for f in ("libllama.so", "libggml.so", "libggml-base.so", "libggml-cuda.so")
        ],
        "cases": digest(training()),
        "words": list(WORDS),
        "seed": SEED,
        "take": TAKE,
        "shape": [WIDTH, GROUPS, UNIT],
    }


def parse(text, count, masks):
    lines = iter(text.splitlines())
    offset, size = map(int, next(lines).split())
    ids = list(map(int, next(lines).split()))
    if offset <= 0 or size != SIZE or ids != [19267, 1488, 57445, 14089]:
        raise ValueError("Wrong labels or span")
    outputs = {}
    for mask in masks:
        rows = []
        for i in range(count):
            m, j, k, *vec = next(lines).split()
            nums = list(map(float, vec))
            if (
                (int(m), int(j)) != (mask, i)
                or not 0 <= int(k) < 131072
                or len(nums) != 5
                or not all(map(math.isfinite, nums))
                or max(nums[1:]) > nums[0] + 1e-5
            ):
                raise ValueError("Invalid causal measurements")
            rows.append([int(k), *nums])
        outputs[str(mask)] = rows
    if next(lines, None) != f"RESTORED {count}" or next(lines, None) is not None:
        raise ValueError("Missing original logits")
    return {"offset": offset, "ids": ids, "values": outputs}


def probe(a, b, panel, masks, log):
    if (
        masks[0] != 0
        or len(set(masks)) != len(masks)
        or any(not 0 <= i <= FULL for i in masks)
    ):
        raise ValueError("Malformed interventions")
    payload = f"{len(panel)} {len(masks)}\n".encode() + b"".join(
        v.request(z[:2]) for z in panel
    )
    payload += (" ".join(map(str, masks)) + "\n").encode()
    with (ROOT / (log + ".log")).open("wb") as trace:
        result = subprocess.run(
            [EXE, a, b], input=payload, stderr=trace, stdout=subprocess.PIPE, check=True
        )
    return parse(result.stdout.decode(), len(panel), masks)


def scores(original, changed, labels):
    """Center each logit change over the four evidence conditions of one question."""
    if (
        not labels
        or len(labels) % 4
        or len(original) != len(labels)
        or len(changed) != len(labels)
    ):
        raise ValueError("Incomplete teacher sets")
    contrast = loss = 0.0
    for i in range(0, len(labels), 4):
        if labels[i : i + 3] != [0, 0, 1] or labels[i + 3] not in (2, 3):
            raise ValueError("Invalid counterfactual order")
        for j in range(i, i + 4):
            token = 2 + labels[j]
            delta = changed[j][token] - original[j][token]
            common = (
                sum(changed[p][token] - original[p][token] for p in range(i, i + 4)) / 4
            )
            contrast += delta - common
            loss += delta - (changed[j][1] - original[j][1])
    return [contrast / len(labels), loss / len(labels)]


def choose(effects):
    if len(effects) != GROUPS or any(
        len(pair) != 2 or not all(map(math.isfinite, pair)) for pair in effects
    ):
        raise ValueError("Invalid ranking")

    def best(key, sign=1):
        return sorted(range(GROUPS), key=lambda i: (-sign * effects[i][key], i))[:TAKE]

    candidates = [
        best(0),
        best(1),
        best(0, -1),
        random.Random(SEED).sample(range(GROUPS), TAKE),
    ]
    return {
        arm: sum(1 << i for i in indices)
        for arm, indices in zip(ARMS, candidates, strict=True)
    }


def derive(result):
    panel = training()[0]
    labels = [r[2] for r in panel]
    vals = result["values"]
    if set(vals) != set(map(str, ORDER)):
        raise ValueError("Incomplete interventions")
    effects = [scores(vals["0"], vals[str(mask)], labels) for mask in SINGLES]
    return {"effects": effects, "masks": choose(effects)}


def checked():
    doc = read(SCAN)
    if (
        doc["config"] != config()
        or digest(doc["data"]) != doc["digest"]
        or doc["choices"] != derive(doc["data"])
        or checksum(EXE) != doc["program"]
    ):
        raise ValueError("Changed ranking")
    return doc


def run():
    cfg = config()
    x.checked(BASE)
    x.checked(DONOR)
    v.t.build(PROGRAM, EXE)
    program = checksum(EXE)
    data = probe(x.path(BASE), x.path(DONOR), training()[0], ORDER, "single")
    choices = derive(data)
    if config() != cfg or checksum(EXE) != program:
        raise ValueError("Inputs changed")
    x.checked(BASE)
    x.checked(DONOR)
    write(
        SCAN,
        {
            "config": cfg,
            "data": data,
            "digest": digest(data),
            "choices": choices,
            "program": program,
        },
    )
    checked()
    print("Verified", len(SINGLES), "interventions and rollback")


if __name__ == "__main__":
    run()
