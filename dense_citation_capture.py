"""Isolate the last measured digit under a one-token intervention on the verdict."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_selector_trial as trial
from binding_portable import checksum
from followups import row
from width_study import read

cap, cases = trial.cap, trial.cases
ROOT = cases.ROOT / "citation"
FILES = (cap.PEAK, cap.GUIDED, cap.WIDE)
PRIMARY = 2 * cases.HALF
REPLAY = [i * 64 + i for i in range(12)]
START = "**If the first verdict changes, which number gets cited?**"


def prefix(q, ids, word):
    center = q["value"] - q["step"]
    if abs(q["step"]) != 1 or not 2 <= center % 10 <= 7 or not 20 <= center < 100:
        raise ValueError("Changed measurement range")
    value = f"{center // 10}.0"
    answer = cap.source.labels(f"{word} {q['card']} {value}", ids)
    if len(answer) != 10 or answer[-3:] != [ids[3], ids[4], 2]:
        raise ValueError("Wrong decimal position")
    return answer[:-2]


def requests(k):
    ids = read(trial.capture().stage(k).marker(k))["data"]["tokens"]
    pairs = cases.checked()[: cases.HALF]
    prompts = []
    for q, (tokens, _) in zip(list(cases.cases())[: cases.HALF], pairs, strict=True):
        a, b = [tokens + prefix(q, ids, word) for word in ("YES", "NO")]
        if len(a) > 512 or [
            i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y
        ] != [len(tokens)]:
            raise ValueError("Changed intervention")
        prompts.extend([a, b])
    if len(set(map(tuple, prompts))) != PRIMARY:
        raise ValueError("Repeated histories")
    for seq in prompts + [prompts[i] for i in REPLAY]:
        yield seq, "-"


@cache
def capture(k):
    if k not in FILES:
        raise ValueError("Wrong layout")
    study = cap.parent.isolated(cap)
    study.N, study.REPLAY = PRIMARY + len(REPLAY), REPLAY
    study.requests = lambda: requests(k)
    study.cases = SimpleNamespace(ROOT=ROOT, READY=cases.READY)
    stage = study.stage(k)
    previous = stage.config

    def config(key):
        cfg, files = previous(key)
        return {
            **cfg,
            "last_digit": checksum(Path(__file__)),
            "primary": read(trial.capture().stage(k).marker(k))["digest"],
        }, files

    stage.config = config
    return study


def checked(k):
    doc = capture(k).check(k)
    if doc["tokens"] != trial.capture_record(k)[0]["tokens"]:
        raise ValueError("Vocabulary changed")
    return doc


def metrics(tops, ids):
    questions = list(cases.cases())[: cases.HALF]
    if len(tops) != PRIMARY or len(ids) != 15 or len(set(ids)) != 15:
        raise ValueError("Unmatched predictions")
    score = []
    for word in range(2):
        output = tops[word::2]
        correct = set()
        cutoff = alternate = unchanged = both = 0
        for i, (q, tok) in enumerate(zip(questions, output, strict=True)):
            value = q["value"]
            if tok == ids[4 + value % 10]:
                correct.add(i)
            elif tok == ids[4 + (value - q["step"]) % 10]:
                cutoff += 1
            elif (
                q["left"] != q["right"] and tok == ids[4 + (value - 2 * q["step"]) % 10]
            ):
                alternate += 1
            if i % 2 and q["left"] != q["right"]:
                both += int({i, i - 1} <= correct)
                unchanged += int(tok == output[i - 1])
        score.append(
            [
                len(correct),
                cutoff,
                alternate,
                cases.HALF - len(correct) - cutoff - alternate,
                both,
                unchanged,
            ]
        )
    flips = sum(a != b for a, b in zip(tops[::2], tops[1::2], strict=True))
    return score, flips


def report():
    rows = []
    for k in FILES:
        if not capture(k).stage(k).marker(k).is_file():
            continue
        doc = checked(k)
        stats, flips = metrics([v[4] for v in doc["records"][:PRIMARY]], doc["tokens"])
        for name, values in zip(("YES", "NO"), stats, strict=True):
            rows.append(row(k, name, *values, flips))
    if not rows:
        return []
    return [
        START
        + " [Force the same output through the decimal point](ACTIVATIONS.md#does-the-verdict-change-which-number-gets-cited) with either YES or NO on the 384 fitting histories. Compare the winning token to three candidate digits. Both and Unchanged switch the card month on 96 conflicting pairs with a fixed verdict. Flips counts changes of the predicted digit or other top token when only the verdict changes and is repeated across a file’s two rows. These are forced prefixes.",
        "",
        "| Joint file | Prefix | Correct | Threshold | Other report | Other | Both /96 | Unchanged /96 | Flips /384 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "citation-features-" + k,
            capture(k).stage(k).marker(k),
            (*cap.d.CMD[:-1], "dense_citation_capture.py", k),
            (trial.capture().stage(k).marker(k),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        name = sys.argv[1]
        capture(name).stage(name).capture(name)
        checked(name)
        print("Verified forced verdicts", name, PRIMARY)
