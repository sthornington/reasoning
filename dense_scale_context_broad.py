"""Check whether the signed correction transfers to reasoning and games."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_factor_trial as trial
import dense_scale_memory_broad as old
import dense_scale_play_report as games
from binding_portable import checksum
from dense_channel_report import table
from followups import row

d, c, j = trial.d, trial.c, trial.j
prior, entry = old.prior, old.entry
SCRIPT = Path(__file__)
TITLE = "**Does Copy help with unaided reasoning and games?**"
ORDER = (d.ZERO, "copy", "negcopy", d.SOURCE)


@cache
def study(original):
    controller = j.d.previous.isolate(prior)
    branch = trial.source if original else trial
    controller.h = branch.d
    controller.q = SimpleNamespace(panel=branch.experiment().panel, TOOLS=branch.TOOLS)
    controller.SCRIPT = SCRIPT
    controller.ORDER = (d.SOURCE,) if original else ORDER[:-1]
    setup = controller.identity

    def identity(w, m):
        return {
            **setup(w, m),
            "original": checksum(prior.SCRIPT),
            "trial": checksum(branch.SCRIPT),
        }

    controller.identity = identity
    return controller


def source(m):
    if m in ("padded", entry.FIT):
        return old.source(m)
    if m not in ORDER:
        raise ValueError("Unknown file")
    return study(m == d.SOURCE)


def marker(m):
    return source(m).stage().marker(c.W, m)


def jobs():
    from campaign import Work

    previous = [marker(entry.FIT), marker("padded")]
    for work in (*study(False).jobs(), *study(True).jobs()):
        yield Work(
            "interaction-" + work.key,
            work.marker,
            work.command,
            (*work.requires, *previous),
        )
        previous.append(work.marker)


def passes(scores, gold):
    def kept(m, k):
        return len(scores[m][k] & gold[k])

    return kept("copy", "unaided") > max(
        kept(m, "unaided") for m in (d.ZERO, d.SOURCE, "negcopy")
    ) and all(kept("copy", k) >= kept(m, k) for k in gold for m in (d.ZERO, d.SOURCE))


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
        refs = ["padded", entry.FIT, d.ZERO, d.SOURCE, "negcopy"]
        for ref in refs:
            if ref == m:
                continue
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
    play = j.d.previous.isolate(games)
    play.TITLE = "**Which moves and answers survive the interaction edit?**"
    play.broad = SimpleNamespace(
        ORDER=ORDER, marker=marker, source=source, prior=prior, c=c, entry=entry
    )
    summary = []
    if set(ORDER) <= scores.keys():
        result = "passed" if passes(scores, gold) else "failed"
        summary = [
            f"Copy {result} the broader comparison. These are previously studied tasks.",
            "",
        ]
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-the-small-interaction-edit-help-unaided-reasoning-and-games). Both presentation orders must pass. Extra counts successes outside the teacher’s set. Before and After count successes shared with the teacher.",
        "",
        *table(
            "From/File/Skill/Teacher/Extra/Before/After/Shared/Gained/Lost/Neither",
            changes,
            3,
        ),
        "Timed calls and reported buffers. Repeat checks agreement between request orders.",
        "",
        *table("File/Order/MiB/Seconds/Tokens/Repeat", costs, 2),
        *summary,
        *play.report(),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        m = sys.argv[1]
        if m not in ORDER:
            raise ValueError("Unknown export")
        source(m).stage().runner().run(c.W, m)
