"""Compare nested cuts on the same independent reasoning and interactive cases."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_entry_broad as entry
import dense_scale_memory_trial as trial
import dense_switch_reason_controls as controls
from binding_portable import checksum
from dense_channel_report import table
from followups import row

d, c, j = trial.d, trial.c, trial.j
prior = entry.prior
SCRIPT = Path(__file__)
TITLE = "**Do the changes in attention memory carry over to reasoning and games?**"
ORDER = tuple(
    method + str(n) for n in (14, 7) for method in ("scrambled", "residual", "memory")
)


@cache
def study():
    controller = j.d.previous.isolate(prior)
    controller.h = d
    controller.q = SimpleNamespace(panel=trial.experiment().panel, TOOLS=trial.TOOLS)
    controller.SCRIPT = SCRIPT
    controller.ORDER = ORDER
    setup = controller.identity

    def identity(w, m):
        return {
            **setup(w, m),
            "original": checksum(prior.SCRIPT),
            "trial": checksum(trial.SCRIPT),
        }

    controller.identity = identity
    return controller


def source(m):
    if m == "padded":
        return controls.study()
    if m == entry.FIT:
        return entry.source(m)
    if m not in ORDER:
        raise ValueError("Unknown replication")
    return study()


def marker(m):
    return source(m).stage().marker(c.W, m)


def jobs():
    from campaign import Work

    previous = [marker(entry.FIT), marker("padded")]
    for work in study().jobs():
        yield Work(
            "next-memory-" + work.key,
            work.marker,
            work.command,
            (*work.requires, *previous),
        )
        previous.append(work.marker)


def report():
    done = [m for m in ORDER if marker(m).is_file()]
    if not done:
        return []
    suite = prior.d.draw().suite()
    cases = suite.dataset()
    qs = cases[0][0]
    draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
    gold = prior.prior.old.prior.earlier.split(suite.teacher(cases), draws)
    scores, costs, changes = {}, [], []
    for m in ("padded", entry.FIT, *done):
        controller = source(m)
        _, runs, docs = controller.stage().runner().checked(c.W, m, cases)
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
        refs = ["padded", entry.FIT]
        method, n = d.study.LAYOUT[m]
        if method == "memory":
            refs.extend([a + str(n) for a in ("residual", "scrambled")])
        if n == 7:
            refs.append(method + "14")
        for ref in refs:
            if ref not in scores:
                continue
            for skill, hits in scores[m].items():
                changes.append(
                    row(
                        ref,
                        m,
                        skill,
                        len(gold[skill]),
                        len(hits - gold[skill]),
                        *prior.prior.retained(scores[ref][skill], hits, gold[skill]),
                    )
                )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#do-the-same-removals-conserve-reasoning-beyond-short-comparisons). Both presentation orders must pass. Extra counts successes outside the teacher’s set. Before and After count successes shared with the teacher.",
        "",
        *table(
            "From/File/Skill/Teacher/Extra/Before/After/Shared/Gained/Lost/Neither",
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
        if m not in ORDER:
            raise ValueError("Unknown export")
        study().stage().runner().run(c.W, m)
