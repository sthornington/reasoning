"""New evidence with crossed lexical polarity, negation and numerical reversals."""

from functools import cache
from pathlib import Path

import dense_three_contrast_panel as prior
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = prior.ROOT / "negation"
READY = ROOT / "panel.json"
N = prior.N
STORE = prior.STORE
SEED = 710721
TERMS = (("higher than", "lower than"), ("above", "below"))
TOPICS = (
    ("ridge", "Wind", "peak wind speed", "Wind speed", "speed"),
    ("lab", "Optics", "mean beam power", "Beam power", "power"),
)
PHRASES = tuple(pair for a, b in TERMS for pair in ((a, b), ("not " + b, "not " + a)))
panel = isolated(prior.previous)
selector = isolated(prior.previous.previous)
selector.SEED = SEED


def excluded():
    return prior.excluded() | set(prior.checked()["names"])


selector.excluded = excluded
panel.ROOT, panel.READY, panel.SCRIPT = ROOT, READY, SCRIPT
panel.SEED, panel.TOPICS, panel.PHRASES = SEED, TOPICS, PHRASES
panel.layout.DOMAINS = TOPICS
panel.select, panel.excluded = selector.select, excluded
original = panel.validate
examples = panel.examples


def config():
    return {
        "source": read(prior.READY)["digest"],
        "script": checksum(SCRIPT),
        "helper": checksum(prior.SCRIPT),
        "generator": checksum(prior.previous.SCRIPT),
        "tokenizer": panel.data.config(),
    }


def matches(qs):
    if len(qs) != N:
        raise ValueError("Incomplete groups")
    for i, q in enumerate(qs):
        if (q["unit"], q["order"], q["word"], q["side"], q["above"]) != (
            i // 32,
            i // 16 % 2,
            i // 4 % 4,
            i // 2 % 2,
            i % 2,
        ):
            raise ValueError("Changed ordering")
        other = qs[i ^ 6]
        lines = q["user"].splitlines()
        pair = other["user"].splitlines()
        if (
            lines[1:] != pair[1:]
            or q["gold"].split()[1:] != other["gold"].split()[1:]
            or q["gold"].split()[0] == other["gold"].split()[0]
            or q["gold"].split()[0] != ("YES" if q["side"] != q["above"] else "NO")
            or (
                i % 8 < 4
                and (
                    pair[0].count(" not ") != 1
                    or pair[0].replace(" not ", " ") != lines[0]
                )
            )
        ):
            raise ValueError("Unmatched negation")


def validate(doc):
    original(doc)
    qs = examples(doc["names"])
    matches(qs)
    prior.check_pairs(qs, doc["prompts"], False)
    other = prior.checked()
    if set(map(tuple, doc["prompts"])) & set(
        map(
            tuple,
            other["train"] + other["prompts"] + prior.previous.checked()["prompts"],
        )
    ):
        raise ValueError("Repeated history")
    return doc


@cache
def checked(file=READY):
    return validate(STORE.load(file, config()))


@cache
def exam():
    return examples(checked()["names"])


panel.config, panel.validate, panel.checked = config, validate, checked


def job():
    from campaign import Work

    return Work(
        "polarity-panel",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--polarity-panel"),
        (prior.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel.prepare()
