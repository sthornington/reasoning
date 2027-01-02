"""Lock independent families for response sorting and collect the same four exits."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_exit as a
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
ROOT = a.ROOT / "sort-transfer"
SEED = 2461109
TEST, p, q = a.TEST, a.p, a.q


@cache
def cohort():
    v = isolated(a.r)
    v.SEED, v.ROOT, v.SCRIPT = SEED, ROOT, SCRIPT
    prior = v.validate

    @cache
    def check():
        known = set(a.previous.requests()) | {k for s in a.ALL for k in a.requests(s)}
        unseen = {k for s in TEST for k in v.requests(s)}
        if len(known) != 3456 or len(unseen) != 1152 or known & unseen:
            raise ValueError("Response panel collision")
        return digest([prior(), a.validate(), checksum(SCRIPT), checksum(a.r.SCRIPT)])

    v.validate = check
    return v


@cache
def capture():
    stage = isolated(a)
    stage.ROOT, stage.SCRIPT, stage.native = ROOT, SCRIPT, a.native
    stage.ALL = TEST
    stage.panel = cohort().panel
    stage.validate = cohort().validate
    stage.requests = cohort().requests
    return stage


def jobs():
    from campaign import Work

    prev = a.marker(TEST[-1])
    for s in TEST:
        dest = capture().marker(s)
        yield Work(
            "portable-exit-sort-capture-" + s,
            dest,
            ("flock", ".local/response-panel.lock", "python3", "-Bu", SCRIPT.name, s),
            (prev,),
        )
        prev = dest
    teacher = p.job()
    yield replace(
        teacher,
        key="portable-exit-sort-teacher",
        marker=cohort().reference(TEST[-1]).marker(p.ref.LONG),
        command=(*teacher.command[:-2], SCRIPT.name, "teacher"),
        requires=(a.fresh().reference(TEST[-1]).marker(p.ref.LONG), prev),
    )


def run(part):
    cohort().validate()
    if part in TEST:
        capture().run(part)
    elif part == "teacher":
        refs = [(mode, cohort().reference(s)) for mode in p.ref.MODES for s in TEST]
        if not all(r.marker(mode).is_file() for mode, r in refs):
            model = p.ref.teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
            for mode, r in refs:
                r.ROOT.mkdir(parents=True, exist_ok=True)
                r.run(mode, model)
        for mode, r in refs:
            r.checked(mode)
    else:
        raise ValueError("Unknown form")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
