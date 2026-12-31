"""Check broader performance at equal storage with no activation or a silenced pair."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_switch_reason as g
from binding_portable import checksum
from dense_channel_report import table
from followups import row

q, j, c, a = g.q, g.j, g.c, g.h.a
SCRIPT = Path(__file__)
ORDER = ("padded", "muted")
START = "**Can storage or silencing explain the broader gains?**"


@cache
def study():
    controller = j.d.previous.isolate(g)
    controller.h = a
    controller.q = SimpleNamespace(panel=lambda mode: q.x.q.replay(), TOOLS=q.TOOLS)
    controller.SCRIPT = SCRIPT
    controller.ORDER = ORDER
    old = controller.identity

    def identity(w, m):
        return {**old(w, m), "controller": checksum(g.SCRIPT)}

    controller.identity = identity
    return controller


def jobs():
    from campaign import Work

    prev = list(g.jobs())
    for item in study().jobs():
        yield Work(
            item.key,
            item.marker,
            item.command,
            (*item.requires, *(k.marker for k in prev)),
        )


def report():
    done = [m for m in ORDER if study().stage().marker(c.W, m).exists()]
    if not done:
        return []
    bench = g.d.draw().suite()
    cases = bench.dataset()
    qs = cases[0][0]
    draws = [{u.uid.rsplit("-", 1)[0] for u in qs[i : i + 112]} for i in (0, 112)]
    gold = g.prior.old.prior.earlier.split(bench.teacher(cases), draws)
    scores = {}
    costs = []
    sizes = set()
    for m in (c.BASE, *g.ORDER, *done):
        if m == c.BASE:
            runner, label = g.compact.stage().runner(), g.t.t.u.PACK
        else:
            src = study() if m in ORDER else g
            runner, label = src.stage().runner(), m
            info = src.identity(c.W, m)
            sizes.add((info["parameters"], info["bytes"], info["model"]))
        _, runs, docs = runner.checked(c.W, label, cases)
        scores[m], same, _ = g.prior.old.audit.result(runs, docs, draws)
        if m in done:
            for order, doc in docs.items():
                costs.append(
                    row(
                        m,
                        order,
                        *g.prior.old.prior.parallel.cost(doc),
                        "yes" if same else "no",
                    )
                )
    if len(sizes) != 1:
        raise ValueError("Unmatched capacity")
    retention = []
    overlap = []
    for control in done:
        for k, hits in scores[control].items():
            before = scores[c.BASE][k]
            retention.append(
                row(
                    control,
                    c.BASE,
                    k,
                    len(gold[k]),
                    *g.prior.retained(before, hits, gold[k]),
                )
            )
            for m in g.ORDER:
                after = scores[m][k]
                retention.append(
                    row(
                        m,
                        control,
                        k,
                        len(gold[k]),
                        *g.prior.retained(hits, after, gold[k]),
                    )
                )
                gain = (after - before) & gold[k]
                loss = (before - after) & gold[k]
                overlap.append(
                    row(
                        m,
                        control,
                        k,
                        len(gain),
                        len(gain & hits),
                        len(loss),
                        len(loss - hits),
                    )
                )
    return [
        START
        + " [Protocol](ACTIVATIONS.md#could-storage-or-silencing-alone-explain-the-game-gains). Padded adds zero factors. Muted cancels the existing channels without adding the product. Both use the same parameter and byte budget as the quarter edits. Count teacher successes that pass in both orders.",
        "",
        *table(
            "File/Reference/Task/Teacher/Before/After/Both/Gained/Lost/Neither",
            retention,
            3,
        ),
        "Gains and losses are measured against Eight. Shared counts the exact changes also observed with the indicated control.",
        "",
        *table("File/Control/Task/Gain/Shared gains/Loss/Shared losses", overlap, 3),
        "Reported runtime buffers and timed calls.",
        "",
        *table("File/Order/MiB/Seconds/Tokens/Repeat", costs, 2),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study().stage().runner().run(c.W, sys.argv[1])
