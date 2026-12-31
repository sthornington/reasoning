"""Test the selected guarded adapter and strength control on two-order reasoning and play."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_channel_trial as previous
import dense_joint_report as prior
import dense_switch_quiet_trial as q
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

h, c, j = q.h, q.c, q.j
d, t = j.d, q.v.t
compact = t.t.prior
SCRIPT = Path(__file__)
ORDER = ("guard-quarter", "quarter")
START = "**Does the guarded comparison edit preserve broader reasoning?**"


def key(w, m):
    if w != c.W or m not in ORDER:
        raise ValueError("Unknown quarter-strength file")
    return w + "-" + m


def identity(w, m):
    return {
        **h.deployment(m)[1],
        "label": key(w, m),
        "driver_pair": checksum(SCRIPT),
        "protocol": checksum(previous.SCRIPT),
        "files": read(h.READY)["digest"],
        "exploratory": True,
    }


def label(w, m):
    if w != c.W:
        raise ValueError("Wrong width")
    return c.RESET if m == previous.RELOAD else m


@cache
def stage():
    trial = j.d.previous.isolate(previous)
    b = q.panel(q.TOOLS)
    trial.a = SimpleNamespace(
        ROOT=h.ROOT, key=key, files=lambda w, m: h.deployment(m)[2]
    )
    trial.EDITS = trial.BROAD = ORDER
    trial.identities = identity
    trial.tool_marker = lambda w, m: b.marker(label(w, m), q.TOOLS)
    trial.tool_checked = lambda w, m: b.stage().t.tool_checked(label(w, m))[0]
    return trial


def jobs():
    from campaign import Work

    b = q.panel(q.TOOLS)
    for m in ORDER:
        deps = [
            h.READY,
            b.marker(c.RESET, q.TOOLS),
            b.marker(m, q.TOOLS),
            d.TEACHER,
            d.SEAL,
            d.INPUTS,
            d.f.p.READY,
        ]
        deps.extend(compact.stage().marker(w, t.t.u.PACK) for w in j.WIDTHS)
        yield Work(
            "forms-broad-" + m,
            stage().marker(c.W, m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )


def report():
    done = [m for m in ORDER if stage().marker(c.W, m).exists()]
    if not done:
        return []
    bench = d.draw().suite()
    study = bench.dataset()
    qs = study[0][0]
    draws = [{u.uid.rsplit("-", 1)[0] for u in qs[i : i + 112]} for i in (0, 112)]
    gold = prior.old.prior.earlier.split(bench.teacher(study), draws)
    tests, costs, scores = [], [], {}
    for m in (t.WIDE, c.BASE, *done):
        if m in (t.WIDE, c.BASE):
            engine = compact.stage().runner()
            w, label = (j.WIDE if m == t.WIDE else c.W), t.t.u.PACK
        else:
            engine = stage().runner()
            w, label = c.W, m
        _, runs, docs = engine.checked(w, label, study)
        scores[m], same, _ = prior.old.audit.result(runs, docs, draws)
        for order, doc in docs.items():
            costs.append(
                row(
                    m,
                    order,
                    *prior.old.prior.parallel.cost(doc),
                    "yes" if same else "no",
                )
            )
    for m in done:
        for k, hits in scores[m].items():
            for ref in (c.BASE, t.WIDE):
                tests.append(
                    row(
                        m,
                        ref,
                        k,
                        len(gold[k]),
                        len(hits),
                        *prior.retained(scores[ref][k], hits, gold[k]),
                    )
                )
    return [
        START
        + " [Protocol](ACTIVATIONS.md#can-the-quarter-strength-edit-preserve-the-other-skills). Both orders must pass. Changes count teacher successes only.",
        "",
        *table(
            "Edit/Reference/Skill/Teacher/Solved/Before/After/Both/Gained/Lost/Neither",
            tests,
            3,
        ),
        "Reported buffers and timed calls. Repeat checks agreement between orders.",
        "",
        *table("File/Order/MiB/Seconds/Tokens/Repeat", costs, 2),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().runner().run(c.W, sys.argv[1])
