"""Matched 120B direct comparison and independent tool use after selector edits."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_binding_trial as trial
import dense_three_span_teacher as reference
from binding_portable import checksum
from width_study import read

d, t, e = trial.d, trial.t, trial.edit
SCRIPT = Path(__file__)
DEST = d.ROOT / "teacher.json"
SESSIONS = d.ROOT / "sessions"
ORDER = e.ORDER[1:]
isolate = t.f.p.tr.trial.isolate


@cache
def exam():
    doc = d.checked()
    items = list(d.examples(doc["names"]))[d.TRAIN :]
    if len(items) != 2 * d.EXAM or len(items) % reference.BATCH:
        raise ValueError("Wrong evaluation split")
    return items


@cache
def teacher():
    z = isolate(reference)
    z.d, z.DEST, z.trial, z.N, z.exam = d, DEST, trial, 2 * d.EXAM, exam
    cfg, verify = z.config, z.checked
    z.config = lambda: {**cfg(), "binding": checksum(SCRIPT)}
    z.checked = lambda file=DEST: verify(file)
    return z


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "deployment": trial.config(arm),
        "benchmark": d.d.tools.old.config(t.base.b.MAIN),
        "original": read(d.prev.sessions().marker(e.span.RESET))["digest"],
    }


@cache
def sessions():
    z = isolate(d.d.tools)
    z.e = SimpleNamespace(ORDER=ORDER, BASE=e.BASE, RESET=e.RESET, path=e.path)
    z.trial, z.ROOT, z.config = trial.stage(), SESSIONS, config
    run = z.stage()
    verify = run.checked

    def checked(name, file=None):
        result = verify(name, file)
        if name == e.BASE:
            before = d.prev.sessions().checked(e.span.BOTH)
            if result[:2] != before[:2] or result[4] != before[4]:
                raise ValueError("Previous tool behavior changed")
        return result

    run.checked = checked
    return run


def jobs():
    from campaign import Work

    deps = [trial.stage().marker(e.RESET), d.prev.sessions().marker(e.span.RESET)]
    yield Work(
        "binding-card-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        tuple(deps),
    )
    for arm in ORDER:
        path = sessions().marker(arm)
        yield Work(
            "binding-search-" + arm,
            path,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "teacher":
            teacher().run()
        else:
            SESSIONS.mkdir(parents=True, exist_ok=True)
            sessions().run(sys.argv[1])
