"""Complete next replies on matched histories, without hints about the required action."""

from functools import cache
from pathlib import Path

import dense_three_recast as fit
import dense_three_span_teacher as reference
import dense_three_topic_teacher as wind
from dense_action_parent import isolated
from memory_watch import prepare_student
from width_study import read

SCRIPT = Path(__file__)
data = fit.data
PANEL = "transfer-openings"
DOMAINS = ("earthquake", "rainfall", "wind")
trial = isolated(fit.sessions.logic)
trial.SCRIPT, trial.ROOT, trial.fit, trial.PANELS = (
    SCRIPT,
    fit.ROOT / "replies",
    fit.model,
    (PANEL,),
)


@cache
def exam():
    qs = reference.exam() + wind.exam()
    if len(qs) != 3 * data.HELD or any(q["index"] < data.d.TRAIN for q in qs):
        raise ValueError("Changed subjects")
    return qs


@cache
def inputs(p):
    if p != PANEL:
        raise ValueError("Unsupported panel")
    source = data.d.checked()
    newer = data.checked()
    histories = source["data"][data.d.N :] + newer[data.WIND]
    training = {tuple(x) for x in fit.orig.examples()[0][: fit.orig.TRAIN]}
    for t in data.TRAIN:
        training.update(tuple(v[2:]) for v in fit.capture.inputs(t))
    training.update(tuple(v[2:]) for v in fit.orig.old.inputs())
    seq = {tuple(x) for x, y in histories}
    if seq & training or len(seq) != len(histories) or len(seq) != len(exam()):
        raise ValueError("Missing histories or training overlap")
    return [[0, 0, *x] for x, y in histories]


trial.inputs = inputs


@cache
def stage(c):
    z = trial.stage(c, PANEL)
    original = z.config

    def config(p, a):
        return {
            **original(p, a),
            "domains": [
                read(file)["digest"]
                for file in (data.d.READY, data.READY, reference.DEST, wind.DEST)
            ],
        }

    z.config = config
    return z


def marker(c):
    return stage(c).marker(PANEL, fit.RESET)


def verify(c):
    fit.checked(c)
    z = stage(c)
    raw, signals, *_ = z.checked(PANEL, fit.BASE)
    if (raw, signals) != z.checked(PANEL, fit.RESET)[:2] or any(
        z.checked(PANEL, a)[1] != signals for a in fit.EDITS
    ):
        raise ValueError("Changed comparison or incomplete restoration")


def run(c, a):
    z = stage(c)
    before = fit.checked(c)
    with trial.physical.engine().active(c):
        prepare_student([SCRIPT.name])
        z.run(PANEL, a)
        raw, signals, seconds, rss = z.checked(PANEL, a)
    if signals != z.checked(PANEL, fit.BASE)[1] or before != fit.checked(c):
        raise ValueError("Changed generation context")
    if a == fit.RESET:
        verify(c)
    print(
        "Verified complete replies",
        c,
        a,
        len(raw),
        round(seconds, 2),
        round(rss, 1),
        flush=True,
    )


def jobs(c):
    from campaign import Work

    driver = fit.f.cap.twin.job(fit.f.cap.twin.CUTS[0]).command[:-2]
    deps = [
        fit.marker(c),
        reference.DEST,
        wind.DEST,
        trial.runner.native(trial.runner.LOGIC).BUILD,
    ]
    for a in fit.ORDER:
        path = stage(c).marker(PANEL, a)
        yield Work(
            "recast-reply-" + c + "-" + a,
            path,
            (*driver, SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
