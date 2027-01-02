"""Freeze the rule fits before an independent test with an unseen signal alphabet."""

import re
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_reasoning_rule as r
from binding_portable import checksum
from dense_action_parent import isolated

g = r.g
SCRIPT = Path(__file__)
ROOT = r.ROOT / "fresh"
SEED = 27010299
PALETTE = dict(
    zip(
        ["gold", "white", "blue", "green", "red", "pink", "yellow", "gray"],
        ["silver", "violet", "orange", "brown", "black", "purple", "amber", "indigo"],
        strict=True,
    )
)
ARMS = (g.BASE, r.t.PARENT, *r.ARMS)


def change(case):
    def color(text):
        return re.sub(
            r"\b(" + "|".join(PALETTE) + r")\b", lambda m: PALETTE[m[0]], text
        )

    user = color(re.sub(r"^Room \d+\.", f"Room {701 + case.pair}.", case.user))
    obs = color(case.observation)
    if (
        obs == case.observation
        or case.user == user
        or [v for k, v in g.RULE.findall(user) if obs == f"The signal is {k}."]
        != [case.target]
    ):
        raise ValueError("Color substitution changed the game")
    return case._replace(user=user, observation=obs)


def runtime(key):
    return r.m.runtime() if key == r.t.PARENT else r.runtime()


@cache
def game():
    unit = isolated(g)
    unit.ROOT, unit.SEED, unit.SCRIPT, unit.ARMS = ROOT, SEED, SCRIPT, ARMS
    router = SimpleNamespace(
        temporary_model=lambda k: runtime(k).temporary_model(k),
        checked=lambda k, panel: runtime(k).checked(k, panel),
        marker=lambda k, panel: runtime(k).marker(k, panel),
    )
    unit.m = SimpleNamespace(r=r.m.r, runtime=lambda: router, DONE=r.DONE, MAIN=r.MAIN)
    original, prior = unit.cases, unit.config

    @cache
    def cases(layout, form):
        return [change(v) for v in original(layout, form)]

    @cache
    def config(arm):
        data = prior(arm)
        unseen = set(unit.prompts())
        seen = set(g.prompts()) | {k for k, _ in r.t.examples()}
        if len(unseen) != 864 or unseen & seen or set(PALETTE) & set(PALETTE.values()):
            raise ValueError("Reused signal test")
        return {**data, "game": checksum(g.SCRIPT), "palette": PALETTE}

    unit.cases, unit.config = cases, config
    return unit


def jobs():
    for task in (*game().students(), game().teacher()):
        yield replace(
            task,
            key=task.key.replace("reasoning-choice-game-", "reasoning-rule-fresh-"),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        game().run(sys.argv[1])
        print("Verified independent signal panel", sys.argv[1])
