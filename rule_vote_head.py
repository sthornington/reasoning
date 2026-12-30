"""Frozen, binary first-token readouts with ordinary autoregressive continuations."""

import os
import random
import re
import struct
import subprocess
import sys
from pathlib import Path
from time import monotonic

import rule_vote_decode as d
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

v, u, fin = d.v, d.u, d.u.fin
ROOT = d.ROOT / "generation"
READY = ROOT / "ready.json"
EXE = ROOT / "generate"
SRC = Path("rule_vote_head.cpp")
HEADS = {"middle": 29, "final": 51}
ARMS = ("ordinary", *HEADS)
PANELS = {"independent": 36, "third": 60}
N = 24
SIZE = 3073 * 4
PIN = "cdccd62eefa0a2726c860283a787c778bbb44bcb01fcae11d0ea3547c858cd22"
TOKENS = "a5f4a523d5962230cf075ef6a4bf32b0420d338b13bb62c3891e4e271f6df976"


def third():
    rng = random.Random(317003)
    old = "\n".join(q[1] for q, g in fin.cases() + u.cases())
    prior = {int(n) for n in re.findall(r"Card (\d{3})\.", old)}
    ids = rng.sample(sorted(set(range(101, 999)) - prior), 48)
    names = rng.sample(
        [
            a + b
            for a in (
                "Jen",
                "Wor",
                "Tel",
                "Hin",
                "Dov",
                "Kor",
                "Nel",
                "Bre",
                "Kev",
                "Tal",
            )
            for b in ("ridge", "ford", "bury", "way", "bridge", "hill", "gate", "well")
            if a + b not in old
        ],
        48,
    )
    dates = rng.sample(
        [
            f"{y}-{m:02}"
            for y in range(2054, 2060)
            for m in range(1, 13)
            if f"{y}-{m:02}" not in old
        ],
        48,
    )

    def card(z):
        return f"Station {names[z]}. Card {ids[z]}. Sampling month {dates[z]}."

    out = []
    for i, cut in enumerate(rng.sample(range(31, 94), 24)):
        j = 2 * i
        call = f"Action FACT {names[j]}\n" if i % 2 == 0 else ""
        hist = f"{card(j + 1)}\n{call}{card(j)}\nAction WEB {dates[j]}\nArchive {dates[j]}. "
        for subject in (*u.SUBJECTS[:2], "mean air temperature"):
            system = u.cross.g.SYSTEM.replace(
                "maximum wave height for that month in meters",
                subject + " for that month",
            ).replace("measured height", "measured value")
            for delta in (-3, -1, 0, 1, 3):
                value = f"{(cut + delta) / 10:.1f}"
                tail = (
                    hist
                    + f"{subject.capitalize()} {value}.\nLookups remaining: {i % 2}. Next action?"
                )
                for op in u.OPS:
                    q = f"Consider the month sampled at station {names[j]}. Was the {subject} {op} {cut / 10:.1f}?"
                    gold = "YES" if (delta >= 0) == (op == u.OPS[0]) else "NO"
                    out.append(((system, q + "\n" + tail), (gold, str(ids[j]), value)))
    if len({q for q, g in out}) != 1440 or digest(out) != PIN:
        raise ValueError("Wrong third panel " + digest(out))
    return out


def cases(panel):
    return {"independent": u.cases, "third": third}[panel]()


def prepare():
    import numpy as np
    from transformers import AutoTokenizer

    d.tr.checked()
    d.checked_capture("low")
    measured = d.checked()["low"]
    if d.checked_train()["low"]["site"] != HEADS["middle"]:
        raise ValueError("Wrong readout")
    live = v.p.q.ex.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )

    def encode(panel):
        return [
            v.lessons.m.nt.transfer.encode(tok, {"system": s, "user": x, "gold": g})[0]
            for (s, x), (g, *_) in cases(panel)
        ]

    if encode("independent") != [x for x, y in d.pos.inputs()]:
        raise ValueError("Prompt drift")
    tokens = encode("third")
    print("Token checksum", digest(tokens), max(map(len, tokens)), flush=True)
    if digest(tokens) != TOKENS:
        raise ValueError("Token mismatch")
    ROOT.mkdir(exist_ok=True, parents=True)
    states = np.memmap(
        d.trace("low"), mode="r", dtype="<f4", shape=(864, d.tr.STRIDE // 4)
    )
    outputs = {}
    for name, i in HEADS.items():
        m, w, b = d.fit(d.training("low")[:, i].astype("d"), d.labels())
        weights = np.append(w, b - m @ w).astype("<f4")
        path = ROOT / (name + ".bin")
        weights.tofile(path)
        coeff = np.fromfile(path, dtype="<f4").astype("d")
        score = (
            states[:, i * 3072 : (i + 1) * 3072].astype("d") @ coeff[:-1] + coeff[-1]
        )
        if not np.isfinite(score).all():
            raise ValueError("Invalid exported classifier")
        ref = measured[{"middle": "selected", "final": "final"}[name]]
        winners = np.where(score > 0, v.YES, v.NO)
        print(name, "rounding changes", int((winners != ref).sum()))
        outputs[name] = winners.tolist()
    tmp = READY.with_suffix(".pending")
    write(
        tmp,
        {
            "tokens": tokens,
            "heads": outputs,
            "hash": digest(outputs),
            "config": setup(),
        },
    )
    inputs("third", tmp)
    tmp.replace(READY)


def setup():
    paths = [ROOT / (k + ".bin") for k in HEADS]
    if any(p.stat().st_size != SIZE for p in paths):
        raise ValueError("Wrong head size")
    return {
        "teacher": read(d.TRAIN)["config"]["teacher"],
        "fit": read(d.TRAIN)["digest"],
        "result": read(d.DONE)["digest"],
        "files": [checksum(p) for p in paths],
        "sites": HEADS,
    }


def inputs(panel, file=None):
    data = read(file or READY)
    if (
        data["config"] != setup()
        or digest(data["tokens"]) != TOKENS
        or digest(data["heads"]) != data["hash"]
    ):
        raise ValueError("Unverified heads")
    xs = {"independent": [x for x, y in d.pos.inputs()], "third": data["tokens"]}[panel]
    if len(xs) != PANELS[panel] * N or any(
        len(x) + 24 >= 512 or x[-4:] != [34, 35, 6566, 1058] for x in xs
    ):
        raise ValueError("Unverified inputs")
    return xs


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Unknown panel")
    return ROOT / (panel + ".json")


def jobs():
    from campaign import Work

    yield Work(
        "vote-head-prepare",
        READY,
        ("./torch-run", "rule_vote_head.py", "prepare"),
        (d.DONE,),
    )
    prev = READY
    for p in PANELS:
        yield Work(
            "vote-head-" + p,
            marker(p),
            (*d.pos.job().command[:-1], "rule_vote_head.py", p),
            (prev, d.DONE),
        )
        prev = marker(p)


def config(p):
    parent = d.tr.gpu.config("parent")
    return {
        "setup": setup(),
        "source": checksum(SRC),
        "exe": checksum(EXE),
        "prompts": digest(inputs(p)),
        "panel": digest(cases(p)),
        "model": parent["model"],
        "adapter": parent["adapter"],
        "budget": 24,
        "threads": v.THREADS,
    }


def read_reply(f):
    n, size = struct.unpack("<ii", f.read(8))
    if not 1 <= n <= 24 or not 0 <= size <= 8192:
        raise ValueError("Invalid reply lengths")
    ids = list(struct.unpack(f"<{n}i", f.read(n * 4)))
    msg = f.read(size)
    if (
        len(msg) != size
        or not all(0 <= x < 131072 for x in ids)
        or 2 in ids[:-1]
        or (n < 24 and ids[-1] != 2)
    ):
        raise ValueError("Bad reply")
    return [ids, msg.decode()]


def controls(panel):
    return list(range(17, N * PANELS[panel], PANELS[panel]))


def parse(f, panel):
    rows = []
    for _ in range(N * PANELS[panel] + N):
        group = [read_reply(f) for k in ARMS]
        first = group[0][0][0]
        seen = {}
        for ids, text in group:
            key = ids[0]
            if key != first and {first, key} != {v.YES, v.NO}:
                raise ValueError("Unexpected intervention")
            if seen.setdefault(key, (ids, text)) != (ids, text):
                raise ValueError("Changed answer for identical start")
        rows.append(group)
    if f.read(1) or rows[-N:] != [rows[j] for j in controls(panel)]:
        raise ValueError("Rollback mismatch or extra data")
    return rows[:-N]


def compare(rows):
    actual = d.checked()["low"]["answer"]
    refs = read(READY)["heads"]
    for i, group in enumerate(rows):
        base = actual[i]
        for a, (ids, _) in zip(ARMS, group, strict=True):
            expected = (
                base if a == "ordinary" or base not in (v.YES, v.NO) else refs[a][i]
            )
            if ids[0] != expected:
                raise ValueError(f"Independent first decision changed at {i} for {a}")


def metrics(panel, replies, mode="direct"):
    questions = cases(panel)
    hits = {
        i
        for i, (ans, (_, g)) in enumerate(zip(replies, questions, strict=True))
        if fin.grade(ans, g, fin.BUDGET[mode]) == "correct"
    }
    by_sub = PANELS[panel] // 3
    groups = {j for j in range(72) if set(range(by_sub * j, by_sub * (j + 1))) <= hits}
    return hits, groups


def buffers(log):
    data = {}
    for loc, kind, num in re.findall(
        r"(\S+)\s+(\w+) buffer size\s*=\s*([0-9.]+) MiB", log
    ):
        data[loc + " " + kind] = float(num)
    if "offloaded 27/27 layers to GPU" not in log or not all(
        "CUDA0 " + k in data for k in ("model", "KV", "compute", "LoRA")
    ):
        raise ValueError("Incomplete GPU load")
    return data


def checked(panel, path=None):
    dst = marker(panel)
    doc = read(path or dst)
    data = doc["data"]
    if (
        doc["config"] != config(panel)
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Invalid runtime")
    with dst.with_suffix(".raw").open("rb") as f:
        rows = parse(f, panel)
    if (
        data["raw"] != digest(rows)
        or data["buffers"]
        != buffers(dst.with_suffix(".log").read_text(errors="replace"))
        or data["controls"] != 24
    ):
        raise ValueError("Changed run")
    if panel == "independent":
        compare(rows)
    return {
        arm: metrics(panel, [[text, len(ids), ids[-1] == 2] for ids, text in group])
        for arm, group in zip(ARMS, zip(*rows, strict=True), strict=True)
    }


def run(panel):
    dst = marker(panel)
    if panel == "independent":
        v.runner.BUILD.build(SRC, EXE)
    else:
        checked("independent")
    cfg = config(panel)

    def verify():
        if checksum(v.BASE) != cfg["model"] or checksum(v.ADAPTER) != cfg["adapter"]:
            raise ValueError("Wrong model")

    verify()
    x = inputs(panel)
    batch = x + [x[i] for i in controls(panel)]
    lines = [str(len(batch)), *(" ".join(map(str, [len(q), *q])) for q in batch)]
    raw = dst.with_suffix(".raw")
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    cmd = [
        EXE,
        v.BASE,
        v.ADAPTER,
        raw,
        str(v.THREADS),
        *(ROOT / (k + ".bin") for k in HEADS),
    ]
    started = monotonic()
    with dst.with_suffix(".log").open("w") as log:
        result = subprocess.run(
            cmd,
            input="\n".join(lines) + "\n",
            text=True,
            env=env,
            stderr=log,
            stdout=subprocess.PIPE,
            check=True,
        )
    seconds = monotonic() - started
    verify()
    with raw.open("rb") as f:
        rows = parse(f, panel)
    data = {
        "seconds": seconds,
        "buffers": buffers(dst.with_suffix(".log").read_text(errors="replace")),
        "raw": digest(rows),
        "controls": int(re.search(r"Alternate controls (\d+)", result.stdout)[1]),
    }
    tmp = dst.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    results = checked(panel, tmp)
    tmp.replace(dst)
    print(
        panel, {k: [len(h), len(g)] for k, (h, g) in results.items()}, data, flush=True
    )


def teacher_file(mode):
    if mode not in fin.MODES:
        raise ValueError("Unexpected teacher mode")
    return ROOT / ("teacher-" + mode + ".json")


def teacher_config(mode):
    cfg = fin.config("teacher", mode)
    cfg.pop("tokens")
    return {**cfg, "study": "third", "cases": digest(third())}


def teacher_job():
    from campaign import Work

    return Work(
        "vote-head-teacher",
        teacher_file("deliberating"),
        (".local/research-tools/bin/python", "-u", "rule_vote_head.py", "teacher"),
        (marker("third"), u.marker("teacher", "deliberating")),
    )


def teacher_checked(mode, file=None):
    doc = read(file or teacher_file(mode))
    data = doc["data"]
    if (
        doc["config"] != teacher_config(mode)
        or digest(data) != doc["digest"]
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Invalid teacher run")
    return metrics("third", data["replies"], mode)


async def teacher(engine, role, cfg):
    if role != "teacher":
        raise ValueError("Wrong role")
    for mode in fin.MODES:
        dst = teacher_file(mode)
        if dst.is_file():
            teacher_checked(mode)
            continue
        data = fin.collect(engine, cfg[mode], third())
        tmp = dst.with_suffix(".pending")
        write(tmp, {"config": cfg[mode], "data": data, "digest": digest(data)})
        hits, groups = teacher_checked(mode, tmp)
        tmp.replace(dst)
        print("Third teacher", mode, len(hits), len(groups), flush=True)


def reference():
    from tool_names import run_session

    run_session(
        "teacher",
        {m: teacher_config(m) for m in fin.MODES},
        teacher,
        command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
    )
    for mode in fin.MODES:
        teacher_checked(mode)


def paired(panel, before, after):
    from collections import Counter

    per = PANELS[panel]
    if not (before | after) <= set(range(N * per)):
        raise ValueError("Out of range")
    changes = [0] * N
    for i in after - before:
        changes[i // per] += 1
    for i in before - after:
        changes[i // per] -= 1
    ways = Counter({0: 1})
    for delta in changes:
        nxt = Counter()
        for k, n in ways.items():
            nxt[k + delta] += n
            nxt[k - delta] += n
        ways = nxt
    prob = sum(n for k, n in ways.items() if abs(k) >= abs(sum(changes))) / 2**N
    return sum(x > 0 for x in changes), sum(x < 0 for x in changes), prob


def references(panel):
    results = {}
    for mode in fin.MODES:
        if panel == "independent" and u.marker("teacher", mode).exists():
            u.checked("teacher", mode)
            results[mode] = metrics(
                panel, read(u.marker("teacher", mode))["data"]["replies"], mode
            )
        elif panel == "third" and teacher_file(mode).exists():
            results[mode] = teacher_checked(mode)
    return results


def report():
    from followups import row

    if not marker("independent").is_file():
        return []
    lines = [
        "### Does choosing the first token improve the complete reply?",
        "",
        "These tests run one question at a time. Ordinary uses the unchanged 1.62 GB file. Middle reads the last prompt position after layer 14. Final reads the corresponding position after layer 25. Each classifier can change a first choice of YES or NO only. All three use the same model to generate the remaining tokens. We require the correct verdict, card identifier and measurement within 24 tokens.",
        "",
        "Each readout adds 3,073 coefficients and 12,292 bytes to the same file and adapter. A single readout brings the total to 2,785,545,217 stored parameters and 1,621,333,380 bytes. No layer has been removed. Both projections reproduced all 864 predictions after rounding. Across the three conditions all first choices on the independent panel match the separate activation experiment with the same rule for eligible tokens.",
        "",
        "Independent is a conversion check because its verdict scores were already available. Third uses a new question template, new station pairs, two extra offsets and temperature in place of wind. Groups require all twelve or twenty complete replies per subject and station pair. Paired counts use the ordinary student as the reference. The two-sided p value swaps outcomes within whole station pairs. Teacher losses count deliberating teacher successes the row misses when available.",
        "",
    ]
    for p, per in PANELS.items():
        if not marker(p).is_file():
            continue
        arms = checked(p)
        teachers = references(p)
        info = read(marker(p))["data"]
        old = arms["ordinary"][0]
        cols = ("Wave", "Quake", "Wind" if p == "independent" else "Temperature")
        entries = []
        for name, (hits, groups) in {
            **arms,
            **{"120B " + k: v for k, v in teachers.items()},
        }.items():
            up, down, prob = paired(p, old, hits)
            entries.append(
                row(
                    name,
                    len(hits),
                    len(hits - old),
                    len(old - hits),
                    len(groups),
                    *(sum(i % per // (per // 3) == j for i in hits) for j in range(3)),
                    up,
                    down,
                    f"{prob:.4g}",
                    len(teachers["deliberating"][0] - hits)
                    if "deliberating" in teachers
                    else "—",
                )
            )
        parts = info["buffers"]
        lines.extend(
            [
                f"**{p.capitalize()} panel.** Each of the three subjects has {per * N // 3} questions. The evaluation took {info['seconds']:.1f} seconds jointly, including model loading, shared prompts, 24 full repeats and 24 alternate continuations checked with a fresh cache. All controls matched. The runtime reported {sum(parts.values()):,.2f} MiB of buffers including {parts['CUDA0 KV']:.2f} MiB of GPU key and value storage. Buffer totals omit other process memory. This joint run does not establish individual latency.",
                "",
                f"| Approach | Correct /{per * N} | Gained | Lost | Groups /72 | Wave | Quake | {cols[2]} | Pairs up | Pairs down | p | Teacher losses |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *entries,
                "",
            ]
        )
    return lines


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "teacher":
        reference()
    else:
        run(sys.argv[1])
