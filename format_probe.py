"""Separate document selection from sensitivity to document order and wording."""

import argparse
import re
from dataclasses import replace

from inquiry import ROOT, cases, directory, expected, parse, prompt, retrieve, write
from skills_probe import load_engine

TREATMENTS = ("unchanged", "order", "correction", "goal", "report", "all")


def transform(text, kind):
    if kind not in TREATMENTS:
        raise ValueError(kind)
    if kind in ("order", "all"):
        text = re.sub(r"B (\d+), A (\d+)\.", r"A \2, B \1.", text)
    if kind in ("correction", "all"):
        text = text.replace("Correction to A, use ", "Correction replaces A with ")
    if kind in ("report", "all"):
        text = re.sub(
            r"Report (\d+) \((\w+), (\w+)\)\. (\w+) measured ",
            r"\2 report \1, \3 mode. \4 ",
            text,
        )
    if kind in ("goal", "all"):
        text = re.sub(
            r"To (minimize|maximize) (\w+), which should it buy, A or B\?",
            lambda m: (
                "Which has "
                + ("smaller" if m[1] == "minimize" else "larger")
                + f" {m[2]}, A or B?"
            ),
            text,
        )
    return text


def probes():
    rows = cases("test")
    dbs = directory(rows)
    result = []
    for kind in TREATMENTS:
        for r in rows:
            if r.variant not in ("original", "changed"):
                continue
            db = dbs[r.variant]
            docs = retrieve(db, r.first, [])
            docs += retrieve(db, r.second, docs)
            assert r.needed in docs
            system, user = prompt(
                replace(r, question=transform(r.question, kind)),
                [transform(d, kind) for d in docs],
                2,
            )
            result.append((kind, r.uid, system, user, expected(r)))
    return result


def evaluate(engine):
    rows = probes()
    data = []
    for j in range(0, len(rows), 40):
        group = rows[j : j + 40]
        outputs = engine.generate([(sys, user) for _, _, sys, user, _ in group], 24)
        for (kind, uid, _, _, gold), (text, _, done) in zip(
            group, outputs, strict=True
        ):
            action, value = parse(text, done)
            data.append(
                {
                    "kind": kind,
                    "uid": uid,
                    "answer": value,
                    "correct": action == "answer" and value == gold,
                }
            )
    return data


def summarize(data):
    for kind in TREATMENTS:
        rows = {r["uid"]: r for r in data if r["kind"] == kind}
        assert len(rows) == 160
        complete = sum(
            rows[f"test-{i}-original"]["correct"]
            and rows[f"test-{i}-changed"]["correct"]
            for i in range(80)
        )
        yield kind, sum(r["correct"] for r in rows.values()), complete


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    a = p.parse_args()
    data = evaluate(load_engine(a.model))
    print(*summarize(data), sep="\n")
    write(ROOT / a.model / "format.json", data)
