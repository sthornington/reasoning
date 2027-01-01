"""Locked replication of the numerical test with new values and identifiers."""

import sys
from functools import cache
from pathlib import Path

import dense_three_boundary_teacher as teacher
import dense_three_tail_fit as fit
import dense_three_word_testbed as words
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

data = fit.states.data
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "replication"
READY, DEST = ROOT / "inputs.json", ROOT / "teacher.json"
SEED = 31874291
NAMES = dict(zip("AMUWYZ", "EFGJRT", strict=True))
PREVIOUS = (data.cases.READY, data.READY, data.additional.READY, words.READY)


@cache
def questions():
    generator = isolated(data.cases)
    generator.SEED = SEED
    out = []
    for q in generator.questions():
        text, n = data.ENTITY.subn(lambda m: NAMES[m[1]] + m[2], q.prompt)
        if n != 3 or data.ENTITY.search(text):
            raise ValueError("Record replacement failed")
        out.append(q._replace(prompt=text))
    if len({q.prompt for q in out}) != data.cases.N:
        raise ValueError("Duplicate prompt")
    return out


@cache
def panel():
    z = isolated(data.cases)
    z.ROOT, z.READY, z.SEED, z.questions = ROOT, READY, SEED, questions
    config = z.config
    z.config = lambda: {
        **config(),
        "generator": checksum(SCRIPT),
        "freeze": read(fit.READY)["digest"],
        "prior_draws": [read(p)["digest"] for p in PREVIOUS],
    }
    check = z.checked

    @cache
    def checked(file=READY):
        ids = check(file)
        used = set(map(tuple, ids))
        for source in (data.cases, data.inputs(), data.additional, words.panel()):
            if used.intersection(map(tuple, source.checked())):
                raise ValueError("Reused replication question")
        return ids

    z.checked = checked
    return z


@cache
def reference():
    z = isolated(teacher)
    z.SCRIPT, z.DEST, z.cases = SCRIPT, DEST, panel()
    return z.reference()


def job():
    from campaign import Work

    return Work(
        "selector-tail-panel",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--selector-tail-panel",
        ),
        (fit.READY, *PREVIOUS),
    )


def reference_job():
    from campaign import Work

    return Work(
        "selector-tail-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "reference"),
        (READY, teacher.DEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["reference"]:
            reference().run()
        elif not sys.argv[1:]:
            panel().prepare()
        else:
            raise ValueError("Unknown replication operation")
