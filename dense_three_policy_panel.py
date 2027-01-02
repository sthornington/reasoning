"""Two measures of transfer after fitting a single action layer to teacher replies."""

import re
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_branch_swap as prior
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
ROOT = prior.ROOT / "actions"
q, ref = prior.q, prior.z.teacher
TRAIN, FRESH, CHANGED = ("initial", "fresh", "reworded")
TEST = (FRESH, CHANGED)
ACTIONS = tuple(x.strip() for x in prior.native.CHOICES) + ("LOOKUP A", "LOOKUP B")
SEED = 78241


def reword(r):
    s, u = r.system, r.user
    if r.skill == q.MATH:
        u = (
            u.replace("A rack holds", "A box contains")
            .replace("A player takes away", "We remove")
            .replace("Are at least", "Does it still contain at least")
            .replace("tiles left?", "tiles?")
        )
    elif r.skill == q.ORDER:
        u = (
            u.replace("finishes before", "arrives earlier than")
            .replace("finishes after", "arrives later than")
            .replace("finish before", "arrive earlier than")
        )
    elif r.skill == q.RIDDLE:
        u = u.replace(
            "Exactly one of these three statements is true.",
            "Two of the three clues below are false.",
        )
    elif r.skill == q.GRID:
        u = u.replace(
            "One fixed rotation or reflection, possibly the identity",
            "One common square symmetry (including no change)",
        )
    elif r.skill == q.PLAY:
        u = re.sub(
            r"Only scanner (.) works. Scanner (.) loses the game.",
            r"Scanner \2 loses the game. Only scanner \1 works.",
            u,
        )
    elif r.skill == q.READ:
        u = u.replace(
            "Permit the load if the recorded weight is at most",
            "Approve the load when the weight does not exceed",
        )
    elif r.skill == q.SEARCH:
        u = re.sub(
            r"(Register [AB] serves \w+\.)( )(Register [AB] serves \w+\.)", r"\3 \1", u
        )
    if u == r.user:
        raise ValueError("Missing held transformation")
    return r._replace(system=s, user=u)


@cache
def panel(split):
    if split == TRAIN:
        return q.panel()
    if split == FRESH:
        return q.build(SEED)
    if split == CHANGED:
        return q.validate([reword(r) for r in panel(FRESH)])
    raise ValueError("Invalid panel")


def all_requests(rows):
    return q.first(rows) + [q.follow(r) for r in rows if r.move]


@cache
def validate():
    frames = [all_requests(panel(s)) for s in (TRAIN, *TEST)]
    if (
        any(len(x) != 384 for x in frames)
        or len({p for frame in frames for p in frame}) != 3 * 384
    ):
        raise ValueError("Repeated requests in train or evaluation")
    return digest(frames)


@cache
def reference(split):
    if split not in TEST:
        raise ValueError("Bad held reference")
    m = isolated(ref)
    m.ROOT = ROOT / "teacher" / split
    m.panel = SimpleNamespace(
        SCRIPT=SCRIPT,
        panel=lambda: panel(split),
        first=q.first,
        advance=q.advance,
        score=q.score,
    )
    old = m.config

    def config(mode):
        return {
            **old(mode),
            "base": checksum(q.SCRIPT),
            "split": split,
            "prompts": validate(),
        }

    m.config = config
    return m


def job():
    r = ref.job()
    return replace(
        r,
        key="actions-reference",
        marker=reference(CHANGED).marker(ref.LONG),
        command=(*r.command[:-2], SCRIPT.name, "teacher"),
        requires=(ref.marker(ref.LONG),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] != ["teacher"]:
            raise ValueError("Unknown reference")
        validate()
        model = ref.teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
        for mode in ref.MODES:
            for split in TEST:
                m = reference(split)
                m.ROOT.mkdir(exist_ok=True, parents=True)
                m.run(mode, model)
