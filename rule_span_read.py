"""Measure forced calculation use outside every family used for depth selection."""

import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import rule_span_files as files
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

s = files.s
inp = s.inputs
w = inp.fresh.work
ROOT = s.ROOT / "read"
INPUT = ROOT / "cases.json"
DONE = ROOT / "scores.json"
EXE = ROOT / "measure"
MODES = (w.VALID, w.ROTATED, w.EMPTY)
SKILLS = ("logic", "riddle")
ARMS = {"intact": 0, **files.ARMS}


def job(make=False):
    from campaign import Work

    if make:
        return Work(
            "rule-span-read-input",
            INPUT,
            ("./torch-run", "rule_span_read.py", "prepare"),
            (inp.DONE,),
        )
    return Work(
        "rule-span-read",
        DONE,
        (*s.j.job().command[:-1], "rule_span_read.py"),
        (INPUT, files.TEST),
    )


def remaining(epoch, skill):
    def family(pair):
        return pair[0][0].rsplit("-", 2)[0]

    used = {family(epoch[i]) for i in inp.pairs(epoch, skill)}
    return [
        i
        for i, pair in enumerate(epoch)
        if pair[0][0].startswith("train-" + skill + "-") and family(pair) not in used
    ]


def targets(encoded):
    if len(encoded) != 3 or any(len(p) != 2 for p in encoded):
        raise ValueError("Missing controls")
    answers = [w.split(y)[1] for _, y in encoded[0]]
    index = inp.fresh.fit.distinguishing(*answers)
    for i in range(2):
        a, b = answers[i][index], answers[1 - i][index]
        prompt = encoded[0][i][0]
        histories = []
        for pair in encoded:
            prefix, body = pair[i]
            start, answer = w.split(body)
            if answer != answers[i] or prefix != prompt or prompt[-1] != 34:
                raise ValueError("Changed prompt or answer")
            histories.append(body[: start - 1])
        real, wrong, empty = histories
        if not real or real == wrong or Counter(real) != Counter(wrong) or empty:
            raise ValueError("Invalid counterfactual")
        for work in histories:
            yield [a, b, prompt + work + [35] + answers[i][:index]]


def input_config():
    return {
        "version": 1,
        "training": digest(read(inp.DONE)),
        "tokens": [w.TOKENS[m] for m in MODES],
    }


def checked_inputs():
    doc = read(INPUT)
    data = doc["data"]
    if (
        doc["config"] != input_config()
        or doc["digest"] != digest(data)
        or len(data) != 300
    ):
        raise ValueError("Incomplete read inputs")
    if any(
        a == b
        or not 1 < len(seq) <= 512
        or any(type(x) is not int or not 0 <= x < 131072 for x in [a, b, *seq])
        for a, b, seq in data
    ):
        raise ValueError("Invalid tokens")
    return data


def prepare():
    from transformers import AutoTokenizer

    cfg = input_config()
    _, epochs, _ = inp.training()
    live = s.j.g.t.r.b.m.r.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    values = []
    for m in MODES:
        full = w.encoded(tok, epochs, m)
        if digest(full) != w.TOKENS[m]:
            raise ValueError("Changed control tokens")
        values.append(full[0])
    rows = []
    for skill, n in zip(SKILLS, (13, 14), strict=True):
        ids = remaining(epochs[0], skill)
        if (
            len(ids) != 25
            or len({epochs[0][i][0][0].rsplit("-", 2)[0] for i in ids}) != n
        ):
            raise ValueError("Changed families")
        for i in ids:
            rows.extend(targets([z[i] for z in values]))
    used = {
        tuple(seq) for group in inp.checked() for _, parts in group for seq in parts
    }
    if any(tuple(seq) in used for _, _, seq in rows) or cfg != input_config():
        raise ValueError("Overlap or inputs changed")
    ROOT.mkdir(parents=True, exist_ok=True)
    write(INPUT, {"config": cfg, "data": rows, "digest": digest(rows)})
    print("Verified held-out decision inputs", len(checked_inputs()))


def sources():
    return (*s.replay.sources()[:2], Path("rule_span_read.cpp").read_text())


def config():
    return {
        "version": 1,
        "program": digest(sources()),
        "inputs": digest(read(INPUT)),
        "trial": digest(read(files.TEST)),
        "files": digest(read(files.DONE)),
    }


def validate(scores):
    if set(scores) != set(ARMS):
        raise ValueError("Missing comparisons")
    for rows in scores.values():
        if len(rows) != 300 or any(
            (hit, other) not in ((0, 0), (0, 1), (1, 0))
            or not math.isfinite(margin)
            or (hit and margin < 0)
            or (other and margin > 0)
            for hit, other, margin in rows
        ):
            raise ValueError("Invalid decisions")


def checked():
    doc = read(DONE)
    scores = doc["scores"]
    if config() != doc["config"] or digest(scores) != doc["digest"]:
        raise ValueError("Different read comparison")
    validate(scores)
    return scores


def run():
    cfg = config()
    rows = checked_inputs()
    scan, _, parent = s.config()
    meta = files.checked()
    files.results()
    for name, content in zip(
        ("network_head.h", "network_body.h", "measure.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(content)
    s.j.g.t.r.test.t.build(ROOT / "measure.cpp", EXE)
    payload = (
        str(len(rows))
        + "\n"
        + "".join(
            " ".join(map(str, (a, b, len(ids), *ids))) + "\n" for a, b, ids in rows
        )
    )
    scores = {}
    for k, n in ARMS.items():
        path = parent if not n else files.path(k)
        expected = scan["source"] if not n else meta[k]["sha256"]
        if checksum(path) != expected:
            raise ValueError("Wrong file")
        with (ROOT / (k + ".log")).open("wb") as log:
            proc = subprocess.run(
                [EXE, path, str(n)],
                input=payload,
                text=True,
                stdout=subprocess.PIPE,
                stderr=log,
                check=True,
            )
        results = []
        for i, line in enumerate(proc.stdout.splitlines()):
            idx, hit, other, margin = line.split()
            if int(idx) != i:
                raise ValueError("Out of order")
            results.append([int(hit), int(other), float(margin)])
        if checksum(path) != expected:
            raise ValueError("Deployment changed")
        scores[k] = results
        print("Checked answer contrasts", k, len(results), flush=True)
    validate(scores)
    if cfg != config():
        raise ValueError("Changed experiment")
    write(DONE, {"config": cfg, "scores": scores, "digest": digest(scores)})
    checked()


def outcome(scores, skill):
    if len(scores) != 300 or skill not in SKILLS:
        raise ValueError("Missing rows")
    start = 150 * SKILLS.index(skill)
    group = scores[start : start + 150]
    modes = [group[i::3] for i in range(3)]
    pairs = [
        {i for i in range(25) if trials[2 * i][0] and trials[2 * i + 1][0]}
        for trials in modes
    ]
    advantage = mean(a[2] - b[2] for a, b in zip(*modes[:2], strict=True))
    return pairs, advantage


def ranks(scores, skill):
    if len(scores) != 300 or skill not in SKILLS:
        raise ValueError("Missing answer comparisons")
    start = 150 * SKILLS.index(skill)
    correct = scores[start : start + 150 : 3]
    lead = {i for i, (_, _, margin) in enumerate(correct) if margin > 0}
    return (
        len(lead),
        sum({i, i + 1} <= lead for i in range(0, 50, 2)),
        sum(v[0] for v in correct),
        sum(v[1] for v in correct),
    )


def report():
    if not DONE.exists():
        return []
    scores = checked()
    results = []
    diagnostic = []
    for skill in SKILLS:
        base = outcome(scores["intact"], skill)[0][0]
        for k in ARMS:
            (correct, rotated, empty), delta = outcome(scores[k], skill)
            diagnostic.append(row(k, skill, *ranks(scores[k], skill)))
            results.append(
                row(
                    k,
                    skill,
                    len(correct),
                    len(rotated),
                    len(empty),
                    len(base & correct),
                    len(correct - base),
                    len(base - correct),
                    f"{delta:.3f}",
                )
            )
    return [
        "### Can the smaller files use a supplied calculation?",
        "",
        "The [forced calculation check](ACTIVATIONS.md#can-a-shorter-model-still-use-a-correct-calculation) excludes the families used in either stage of depth selection. Each task has 25 training pairs. A hit requires the correct distinguishing token to win over the entire vocabulary for both answers. Correct supplies solver work, Rotated shuffles values among labels and Empty omits work. Kept, gained and lost compare correct histories with the intact student. Advantage is the mean logit margin over the opposite answer with correct work minus the corresponding margin with rotated work. Cases within a family are related. The file never has to generate its own work in this check.",
        "",
        "| File | Task | Correct | Rotated | Empty | Kept | Gained | Lost | Advantage |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        "A second diagnostic asks whether the correct token outranks the one for the opposite answer after correct work. Lead uses a strict positive margin. Paired lead requires it in both directions. Correct top and Opposite top compare each of the two tokens with the full vocabulary. This comparison was added after seeing the low hit rates. Restricting the options would give the student extra information.",
        "",
        "| File | Task | Lead /50 | Paired lead /25 | Correct top /50 | Opposite top /50 |",
        "|---|---|---:|---:|---:|---:|",
        *diagnostic,
        "",
    ]


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif not sys.argv[1:]:
        run()
    else:
        raise ValueError("Bad operation")
