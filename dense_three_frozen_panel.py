"""Matched numerical and idiomatic comparisons for a frozen cross-size transfer."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_negation_panel as parent
import dense_three_negation_teacher as teacher
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = parent.ROOT / "frozen"
READY = ROOT / "panel.json"
N = parent.N
SEED = 842235
TERMS = (("higher than", "lower than"), ("north of", "south of"))
TOPICS = (
    ("gallery", "Admissions", "average ticket price", "Ticket price", "price"),
    ("market", "Retail", "mean unit cost", "Unit cost", "cost"),
)
base = isolated(parent)
panel = base.panel
panel.ROOT, panel.READY, panel.SCRIPT = ROOT, READY, SCRIPT
panel.SEED = base.selector.SEED = SEED
panel.TOPICS = panel.layout.DOMAINS = TOPICS
panel.PHRASES = tuple(
    pair for a, b in TERMS for pair in ((a, b), ("not " + b, "not " + a))
)
examples = panel.examples
STORE = parent.STORE


def excluded():
    return parent.excluded() | set(parent.checked()["names"])


base.selector.excluded = panel.excluded = excluded


def config():
    return {
        "parent": read(parent.READY)["digest"],
        "base": base.config(),
        "panel": checksum(parent.SCRIPT),
        "source": checksum(SCRIPT),
        "seed": SEED,
    }


def matched(qs):
    parent.matches(qs)
    for i, q in enumerate(qs):
        other = qs[i ^ 8]
        phrase = panel.PHRASES[q["word"]][q["side"]]
        equivalent = panel.PHRASES[other["word"]][other["side"]]
        if (
            q["gold"] != other["gold"]
            or q["system"] != other["system"]
            or q["user"].count(" " + phrase + " ") != 1
            or q["user"].replace(" " + phrase + " ", " " + equivalent + " ")
            != other["user"]
        ):
            raise ValueError("Unmatched paraphrase")


def validate(doc):
    base.validate(doc)
    matched(examples(doc["names"]))
    if set(map(tuple, doc["prompts"])).intersection(
        map(tuple, parent.checked()["prompts"])
    ):
        raise ValueError("Repeated evaluation")
    return doc


@cache
def checked(file=READY):
    return validate(STORE.load(file, config()))


@cache
def exam():
    return examples(checked()["names"])


panel.config, panel.validate, panel.checked, panel.exam = (
    config,
    validate,
    checked,
    exam,
)
reference = isolated(teacher)
reference.panel, reference.SCRIPT = panel, SCRIPT
reference.SHORT, reference.LONG = ROOT / "direct.json", ROOT / "thinking.json"
old_config = reference.config


@cache
def teacher_config(long):
    return {**old_config(long), "driver": checksum(teacher.SCRIPT)}


reference.config = teacher_config


def job():
    from campaign import Work

    return Work(
        "frozen-panel",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--frozen-panel"),
        (parent.READY,),
    )


def teacher_job():
    j = reference.job()
    return replace(
        j,
        key="frozen-reference",
        command=(*j.command, "teacher"),
        requires=(READY, teacher.LONG),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["teacher"]:
            reference.run()
        elif not sys.argv[1:]:
            panel.prepare()
        else:
            raise ValueError("Unexpected overrides")
