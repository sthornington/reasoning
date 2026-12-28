"""Localize failures between forming an expression, computing a subtotal and finishing."""

import argparse
import re
import time

import digit_completion as c
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

live = c.sc.live
ROOT = c.ROOT / "stage"
ARMS = ("small", "block-match", "block-wide", "wide")
MODES = ("question", "expression", "subtotal", "altered")
LIMIT = 128


def marker(k):
    if k not in ARMS:
        raise ValueError("Unknown probe")
    return ROOT / (k + ".json")


def tokens(text):
    if not text.isascii():
        raise ValueError("Unexpected encoding")
    return [1000 + ord(ch) for ch in text]


def prepare(row, work, answer, index):
    ids, (q, space, last), _ = row
    parts = re.fullmatch(r"(.+=)([0-9]+)\. ([0-9]+)([+-][0-9]+)", work)
    if (
        not parts
        or ids[q] != 34
        or ids[space - 1 : space + 1] != [35, 1032]
        or last != len(ids) - 1
    ):
        raise ValueError("Unexpected input layout")
    if ids[q + 1 : space - 1] != tokens(work) or c.split(row, "whole")[1] != tokens(
        answer
    ) + [2]:
        raise ValueError("Different calculation tokens")
    expr, number, repeated, operand = parts.groups()
    n = int(number)
    if number != repeated or n + int(operand) != int(answer):
        raise ValueError("Incorrect subtotal")
    shift = 3 if (index // 2) % 2 else -3
    if len(str(n + shift)) != len(number):
        shift = -shift
    if len(str(n + shift)) != len(number) or n + shift <= 0:
        raise ValueError("Cannot preserve width")
    bare = ids[: q + 1]
    before = bare + tokens(expr)
    prompts = {
        "question": bare,
        "expression": before,
        "subtotal": before + tokens(number + "."),
        "altered": before + tokens(str(n + shift) + "."),
    }
    return prompts, (answer, str(int(answer) + shift), tokens(number + "."))


def panel():
    rows = c.cached()
    questions = c.c.prompts()[400:]
    result = [
        prepare(row, w, a, j)
        for j, (row, (_, w, a)) in enumerate(zip(rows, questions, strict=True))
    ]
    if len(result) != 400:
        raise ValueError("Incomplete panel")
    for j in range(0, 400, 2):
        (a, x), (b, y) = result[j : j + 2]
        if (
            int(x[1]) + 1 != int(y[1])
            or int(x[0]) + 1 != int(y[0])
            or x[2] != y[2]
            or a["question"] == b["question"]
        ):
            raise ValueError("Different paired contrast")
    return result


def config(k):
    marker(k)
    return {
        **c.config(k),
        "stage_version": 1,
        "modes": list(MODES),
        "limit": LIMIT,
        "stages": digest(panel()),
    }


def score(data):
    cases = panel()
    if set(data) != set(MODES):
        raise ValueError("Missing prefix intervention")
    out = {}
    for mode, record in data.items():
        if not 0 < record["seconds"] < 1e5:
            raise ValueError("Invalid timing")
        hit, implied, subtotal, unfinished = set(), set(), set(), set()
        for i, ((_, (answer, alt, prefix)), (text, seq)) in enumerate(
            zip(cases, record["rows"], strict=True)
        ):
            if not seq or len(seq) > LIMIT or 2 in seq[:-1]:
                raise ValueError("Invalid generation")
            if seq[-1] != 2:
                if text or len(seq) != LIMIT:
                    raise ValueError("Missing end token")
                unfinished.add(i)
            if text and 35 not in seq:
                raise ValueError("Missing closing work marker")
            if text == answer:
                hit.add(i)
            if text == alt:
                implied.add(i)
            if mode == "expression" and seq[: len(prefix)] == prefix:
                subtotal.add(i)
        out[mode] = (hit, implied, subtotal, unfinished)
    return out


def checked(k):
    rec = read(marker(k))
    if rec["config"] != config(k) or rec["digest"] != digest(rec["data"]):
        raise ValueError("Changed stage experiment")
    return score(rec["data"])


def run(k):
    cfg = config(k)
    cases = panel()
    ROOT.mkdir(parents=True, exist_ok=True)
    model, adapter = c.state_tools.adapter_files(c.sc.ALL[k])

    def verify():
        if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Unverified weights")

    verify()
    data = {}
    with (
        marker(k).with_suffix(".log").open("w") as log,
        live.server(
            model,
            str(c.sc.route.executable(k) or live.BINS / "llama-server"),
            slots=live.BATCH,
            log=log,
            context_per_slot=live.pr.CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        live.verify_adapter(client, adapter)
        live.pr.check_template(client)
        engine = live.pr.Portable(client, live.BATCH, "deliberating")
        for mode in MODES:
            inputs = [x[mode] for x, _ in cases]
            rows = []
            if any(len(ids) + LIMIT >= live.pr.CONTEXT for ids in inputs):
                raise ValueError("Exceeded context")
            start = time.monotonic()
            for j in range(0, len(inputs), live.BATCH):
                for rec in engine.complete(inputs[j : j + live.BATCH], LIMIT):
                    text, _, _ = engine.decode(rec, LIMIT)
                    rows.append([text, rec["tokens"]])
            data[mode] = {"rows": rows, "seconds": time.monotonic() - start}
            print(mode, len(rows), round(data[mode]["seconds"], 2), flush=True)
        live.verify_adapter(client, adapter)
    verify()
    expected = score(data)
    if cfg != config(k):
        raise ValueError("Changed source")
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    if checked(k) != expected:
        raise ValueError("Failed scoring replay")


def jobs():
    from campaign import Work

    for k in ARMS:
        yield Work(
            "digit-stage-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "digit_stage.py",
                k,
            ),
            (c.marker(k), c.INPUTS),
        )


def matched(rec):
    correct = rec["subtotal"][0]
    original, alternate = rec["altered"][:2]
    if original & alternate:
        raise ValueError("Impossible paired answer")
    changed = correct & alternate
    held = correct & original
    return (
        len(correct),
        len(held),
        len(changed),
        len(correct - held - changed),
        *(sum(i // 100 % 2 == j for i in changed) for j in (0, 1)),
    )


def report():
    from followups import row

    runs = {k: checked(k) for k in ARMS if marker(k).is_file()}
    if not runs:
        return []
    labels = {"small": "1.71B", "wide": "2.69B", **c.sc.route.hybrid.FILES}
    lines = [
        "## Which supplied step helps the student finish?",
        "",
        "This [diagnostic](ACTIVATIONS.md#which-intermediate-result-makes-the-repair-useful) allows 128 generated tokens after each cutoff. The first condition gives only the question, the next includes the expression up to the subtotal equals sign, and the third supplies the correct subtotal. For subtraction the expression already includes the correct multiplication. The fourth condition shifts the supplied subtotal by three. All prompts leave the last operation and the entire answer to the student.",
        "",
        "Correct counts exact answers to the original question. Shifted counts answers consistent with the altered subtotal, including coincidental matches in the clean conditions. Gained and Lost compare with the question alone. Prefix counts exact subtotal digits and period after the expression, which can miss alternate correct paths. Unfinished counts replies reaching the limit without an end token.",
        "",
        "| File | Through | Correct /400 | Pairs /200 | Shifted /400 | Gained | Lost | Prefix /400 | Unfinished |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, rec in runs.items():
        base = rec["question"][0]
        for mode in MODES:
            hit, alt, pre, end = rec[mode]
            lines.append(
                row(
                    labels[k],
                    mode,
                    len(hit),
                    sum(j in hit and j + 1 in hit for j in range(0, 400, 2)),
                    len(alt),
                    len(hit - base),
                    len(base - hit),
                    len(pre) if mode == "expression" else "–",
                    len(end),
                )
            )
    lines += [
        "",
        "### Which correct answers follow an incorrect subtotal?",
        "",
        "Restrict the analysis to questions solved when the correct subtotal was supplied. Change only that subtotal by three units. Stayed counts answers that remain correct. Followed counts answers that change by exactly the amount implied by the incorrect subtotal. Other includes all remaining replies. The last two columns split Followed by task. Rows can cover different subsets, so compare raw counts as well as conditional rates.",
        "",
        "| File | Correct with subtotal | Stayed | Followed | Other | Subtract | Add |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(row(labels[k], *matched(rec)) for k, rec in runs.items())
    return [*lines, ""]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=ARMS)
    run(parser.parse_args().model)
