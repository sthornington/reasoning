"""Hold the rooms and rules fixed and change only the signal words in paired tests."""

import re
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_reasoning_binding_edit as edit
import dense_reasoning_binding_switch as switch
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

g, k, t = edit.g, edit.k, edit.t
SCRIPT = Path(__file__)
ROOT = edit.ROOT / "transfer"
SAME, NEW = SETS = ("colors", "nouns")
SEED = 17871893
MAPPING = dict(
    zip(
        t.fresh.PALETTE,
        ("salt", "mint", "stone", "lake", "snow", "oak", "rain", "sand"),
        strict=True,
    )
)
ARMS = (g.BASE, k.PARENT, switch.CHOOSE, switch.LETTER, *edit.ARMS, k.f.FIXED)


def transform(row, group):
    if group not in SETS:
        raise ValueError("Unknown signal group")
    user = re.sub(r"^Room \d+\.", f"Room {901 + row.pair}.", row.user)
    if user == row.user:
        raise ValueError("Room identity did not change")
    obs = row.observation
    if group == NEW:

        def change(text):
            return re.sub(
                r"\b(" + "|".join(MAPPING) + r")\b", lambda m: MAPPING[m[0]], text
            )

        user, obs = change(user), change(obs)
    names = set(MAPPING if group == SAME else MAPPING.values())
    rules = g.RULE.findall(user)
    if (
        len(rules) != 2
        or not {name for name, _ in rules} <= names
        or [code for name, code in rules if obs == f"The signal is {name}."]
        != [row.target]
    ):
        raise ValueError("Wrong observed rule")
    return row._replace(user=user, observation=obs)


def runtime(arm):
    if arm == k.PARENT:
        return k.m.runtime()
    if arm == k.f.FIXED:
        return k.runtime()
    if arm in switch.ARMS:
        return switch.runtime()
    if arm not in edit.ARMS:
        raise ValueError("Missing student")
    return edit.runtime()


@cache
def game(group):
    if group not in SETS:
        raise ValueError("Unrecognized panel")
    unit = isolated(g)
    unit.ROOT, unit.SEED, unit.SCRIPT, unit.ARMS = ROOT / group, SEED, SCRIPT, ARMS
    router = SimpleNamespace(
        temporary_model=lambda name: runtime(name).temporary_model(name),
        checked=lambda name, panel: runtime(name).checked(name, panel),
        marker=lambda name, panel: runtime(name).marker(name, panel),
    )
    unit.m = SimpleNamespace(
        r=k.m.r, runtime=lambda: router, DONE=edit.DONE, MAIN=edit.MAIN
    )
    original, prior = unit.cases, unit.config

    @cache
    def cases(layout, form):
        return [transform(row, group) for row in original(layout, form)]

    @cache
    def config(arm):
        validate()
        return {
            **prior(arm),
            "group": group,
            "game": checksum(g.SCRIPT),
            "control": read(k.DONE)["digest"],
            "conditional": read(switch.DONE)["digest"] if arm in switch.ARMS else None,
            "vocabulary": MAPPING,
        }

    unit.cases, unit.config = cases, config
    return unit


@cache
def validate():
    names = set(MAPPING.values())
    if len(names) != 8 or names & (set(MAPPING) | set(t.fresh.PALETTE.values())):
        raise ValueError("Repeated alphabet")
    prior = set(g.prompts()) | set(t.fresh.game().prompts())
    for part in t.examples():
        prior.update(key for key, _ in part)
    left, right = map(game, SETS)
    a, b = set(left.prompts()), set(right.prompts())
    if len(a | b) != 1728 or (a | b) & prior:
        raise ValueError("Reused history")
    seen = set()
    for pair in g.parts():
        for x, y in zip(left.cases(*pair), right.cases(*pair), strict=True):
            expected = x._replace(user=re.sub(r"^Room \d+\.", "Room 0.", x.user))
            if transform(expected, NEW) != y or x.user == y.user:
                raise ValueError("Signal replacement broke matching")
            seen.update(word for word, _ in g.RULE.findall(y.user))
    if seen != names:
        raise ValueError("Not all test words used")
    return True


def jobs():
    for group in SETS:
        unit = game(group)
        for job in (*unit.students(), unit.teacher()):
            cmd = (*job.command[:-1], group, job.command[-1])
            yield replace(
                job,
                command=cmd,
                key=job.key.replace(
                    "reasoning-choice-game-", f"reasoning-binding-{group}-"
                ),
                requires=(*job.requires, edit.DONE, k.DONE),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        _, panel, arm = sys.argv
        game(panel).run(arm)
        print("Verified matched-signal results", panel, arm)
