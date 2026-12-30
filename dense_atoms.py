"""Capture last-layer decisions for separate truth tests in a small dense model."""

import math
import re
import subprocess
from pathlib import Path
from time import monotonic

import dense_deduction as t
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d = t.d
ROOT = d.ROOT / "atoms"
EXE = ROOT / "measure"
TRACE = ROOT / "states.bin"
DONE = ROOT / "training.json"
IDS = (57445, 14089, 11118, 1925, 2295, 3300, 3946, 1349, 1398, 1359, 1407)
LABELS = ("YES", "NO", "zero", "one", "two", "three", "four", "A", "B", "C", "D")
CLAIM = re.compile(r"The holder is (?:not )?one of \[[A-Za-z]+(?:, [A-Za-z]+)?\]\.")


def parse(text):
    prefix, rest = text.split(" holds a key. ")
    if not prefix.startswith("One of "):
        raise ValueError("Unrecognized puzzle")
    names = tuple(prefix[7:].split(", "))
    need, rest = rest.split(". ", 1)
    rules = {
        **{f"The number of true statements must be {j}": j for j in (1, 2, 3)},
        "Exactly one of these four statements is true": 1,
    }
    claims = tuple(CLAIM.findall(rest))
    if (
        need not in rules
        or len(names) != 4
        or len(set(names)) != 4
        or len(claims) != 4
        or rest
        not in [
            " ".join(claims) + f" Who holds it? Give only the {k}."
            for k in ("letter", "name")
        ]
    ):
        raise ValueError("Unexpected syntax")
    return names, rules[need], claims


def judge(name, claim):
    return f"Assume {name} holds the key. Statement: {claim} Is the statement true? Reply YES or NO."


def prompts(parsed):
    return [judge(name, claim) for name in parsed[0] for claim in parsed[2]]


def train():
    answers = t.teacher.responses("fit")
    if digest(answers) != read(t.teacher.DONE)["fit"]:
        raise ValueError("Teacher replies changed")
    rows = []
    for q, r in zip(t.rows(t.TRAIN), answers, strict=True):
        if r["finished"] and r["answer"] == q.gold:
            parts = parse(q.prompt)
            rows.append((parts, parts[0].index(r["answer"])))
    if len(rows) != 98:
        raise ValueError("Unexpected number of teaching cases")
    cases = list(dict.fromkeys(s for parts, _ in rows for s in prompts(parts)))
    return rows, cases


def sources():
    return (*t.c.sources()[:2], Path("dense_atoms.cpp").read_text())


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, src in zip(
        ("network_head.h", "network_body.h", "measure.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(src)
    t.c.b.v.t.build(ROOT / "measure.cpp", EXE)


def config():
    return {
        "version": 1,
        "source": digest(sources()),
        "probe": checksum(EXE),
        "libs": t.config(t.TRAIN)["runtime"],
        "model": d.packed()["model"],
        "teacher": read(t.teacher.DONE)["fit"],
        "training": digest(train()),
        "system": t.g.DIRECT,
        "ids": list(IDS),
    }


def decode(raw, count):
    first, *lines = raw.decode().splitlines()
    if list(map(int, first.split())) != list(IDS) or len(lines) != count:
        raise ValueError("Invalid tokenization or count")
    output = []
    for i, line in enumerate(lines):
        idx, n, top, *values = line.split()
        scores = list(map(float, values))
        if (
            int(idx) != i
            or not 6 < int(n) <= 512
            or not 0 <= int(top) < 131072
            or len(scores) != len(IDS)
            or not all(map(math.isfinite, scores))
            or (int(top) in IDS and scores[IDS.index(int(top))] != max(scores))
        ):
            raise ValueError("Invalid response")
        output.append([int(n), int(top), scores])
    return output


def run(prompts, label, adapter=None, *, keep=False):
    payload = f"{len(prompts)} {int(keep)}\n".encode() + b"".join(
        t.c.b.v.request((t.g.DIRECT, s)) for s in prompts
    )
    tmp = ROOT / (label + ".partial")
    log = ROOT / (label + ".log")
    start = monotonic()
    with log.open("wb") as stream:
        raw = subprocess.check_output(
            [EXE, t.model(t.BASE), adapter or "none", tmp, "gpu"],
            stderr=stream,
            input=payload,
        )
    elapsed = monotonic() - start
    values = decode(raw, len(prompts))
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or tmp.stat().st_size != int(keep) * len(prompts) * (t.W + t.DIM) * 4
    ):
        raise ValueError("Wrong offload or capture length")
    if keep:
        tmp.replace(TRACE)
    else:
        tmp.unlink()
    return {"rows": values, "seconds": elapsed, "prompts": digest(prompts)}


def checked(file=DONE):
    doc = read(file)
    data = doc["data"]
    items = train()[1]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or len(data["rows"]) != len(items)
        or digest(items) != data["prompts"]
        or checksum(TRACE) != data["states"]
        or TRACE.stat().st_size != len(items) * (t.W + t.DIM) * 4
    ):
        raise ValueError("Invalid fitting trace")
    return data


def capture():
    if DONE.exists():
        checked()
        return
    build()
    cfg = config()
    if checksum(t.model(t.BASE)) != cfg["model"]:
        raise ValueError("Changed model")
    data = run(train()[1], "train", keep=True)
    data["states"] = checksum(TRACE)
    if config() != cfg or checksum(t.model(t.BASE)) != cfg["model"]:
        raise ValueError("Changed inputs")
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified", len(data["rows"]), "atomic observations", flush=True)


def job():
    from campaign import Work

    return Work(
        "atoms-observe",
        DONE,
        (*d.job().command[:-2], "dense_atoms.py"),
        (d.DONE, t.teacher.DONE, t.marker(t.TRAIN)),
    )


if __name__ == "__main__":
    capture()
