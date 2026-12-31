"""Apply the frozen entry edits to the two-order reasoning and interactive panel."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_entry_trial as trial
import dense_switch_reason as prior
from binding_portable import checksum
from dense_channel_report import table
from followups import row

c, j, d = trial.c, trial.j, trial.d
FIT = d.e.FIT
ORDER = (FIT, d.ZERO, d.MEAN, d.ANSWER, d.REVERSE)
SCRIPT = Path(__file__)
TITLE = "**Does the work-opening intervention transfer to reasoning and games?**"


@cache
def stages(original):
    ctx = j.d.previous.isolate(prior)
    if original:
        ctx.h = SimpleNamespace(
            ROOT=d.ROOT, READY=d.x.d.READY, deployment=d.x.deployment
        )
        panel = trial.previous.experiment().panel
        ctx.ORDER = (FIT,)
    else:
        ctx.h = d
        panel = trial.experiment().panel
        ctx.ORDER = ORDER[1:]
    ctx.q = SimpleNamespace(panel=panel, TOOLS=prior.q.TOOLS)
    ctx.SCRIPT = SCRIPT
    setup = ctx.identity

    def identity(w, m):
        return {
            **setup(w, m),
            "baseline_controller": checksum(prior.SCRIPT),
            "entry_trial": checksum(trial.SCRIPT),
        }

    ctx.identity = identity
    return ctx


def source(m):
    if m not in ORDER:
        raise ValueError("Unknown entry file")
    return stages(m == FIT)


def jobs():
    from campaign import Work

    prev = [trial.sealed().marker(c.RESET, trial.t.LONG)]
    for original in (True, False):
        z = stages(original)
        for item in z.jobs():
            yield Work(
                "entry-" + item.key,
                item.marker,
                item.command,
                tuple(dict.fromkeys((*item.requires, *prev))),
            )
            prev.append(item.marker)


def report():
    done = [m for m in ORDER if source(m).stage().marker(c.W, m).exists()]
    if not done:
        return []
    suite = prior.d.draw().suite()
    cases = suite.dataset()
    questions = cases[0][0]
    draws = [
        {q.uid.rsplit("-", 1)[0] for q in questions[i : i + 112]} for i in (0, 112)
    ]
    gold = prior.prior.old.prior.earlier.split(suite.teacher(cases), draws)
    scores = {}
    costs, changes = [], []
    for m in done:
        z = source(m)
        _, runs, docs = z.stage().runner().checked(c.W, m, cases)
        scores[m], same, _ = prior.prior.old.audit.result(runs, docs, draws)
        for name, doc in docs.items():
            costs.append(
                row(
                    m,
                    name,
                    *prior.prior.old.prior.parallel.cost(doc),
                    "yes" if same else "no",
                )
            )
    for m in done:
        for ref in (FIT, d.ZERO, d.REVERSE, d.ANSWER):
            if (
                ref not in scores
                or ref == m
                or ref not in (FIT, d.ZERO)
                and m != d.MEAN
            ):
                continue
            for skill, hits in scores[m].items():
                changes.append(
                    row(
                        ref,
                        m,
                        skill,
                        len(gold[skill]),
                        len(hits),
                        *prior.prior.retained(scores[ref][skill], hits, gold[skill]),
                    )
                )
    return [
        TITLE
        + " [Test](ACTIVATIONS.md#does-the-work-opening-intervention-improve-other-skills). Both request orders must succeed. Fit is the original physical cut and Zero uses the same factor count as Work. Solved includes any successes beyond the teacher. Before and After count teacher successes only.",
        "",
        *table(
            "From/File/Skill/Teacher/Solved/Before/After/Shared/Gained/Lost/Neither",
            changes,
            3,
        ),
        "Timed calls and reported buffers. Repeat checks agreement between request orders.",
        "",
        *table("File/Order/MiB/Seconds/Tokens/Repeat", costs, 2),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        m = sys.argv[1]
        source(m).stage().runner().run(c.W, m)
