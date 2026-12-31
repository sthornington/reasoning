"""Run both pre-existing comparison panels required before autonomous search."""

import sys
from pathlib import Path

import dense_scale_entry_report as entry
import dense_scale_path_balance_trial as split
from dense_channel_report import table
from followups import row

SCRIPT = Path(__file__)
DRIVERS = {"path": split.old, "split-reader": split}
q, t, c = entry.q, entry.t, entry.c
PANELS = (q.FIRST, q.SECOND)


def jobs(name):
    from campaign import Work

    driver = DRIVERS[name]
    controls = []
    for mode in PANELS:
        for item in driver.controller.jobs(mode):
            if item.command[-3:-1] != (driver.SCRIPT.name, mode):
                raise ValueError("Wrong panel command")
            command = (*item.command[:-3], SCRIPT.name, name, mode, item.command[-1])
            deps = (*item.requires, driver.sealed().marker(c.RESET))
            if driver is split:
                deps += (split.balance.AUDIT,)
            controls.append(
                Work(
                    name + "-" + item.key.removeprefix("entry-"),
                    item.marker,
                    command,
                    deps,
                )
            )
    targets = set(next(driver.jobs(driver.TOOLS)).requires)
    if len({v.marker for v in controls} & targets) != len(PANELS):
        raise ValueError("Missing direct control")
    yield from controls


def run(name, mode, m):
    driver = DRIVERS[name]
    if mode not in PANELS or m not in (*driver.d.ARMS, c.RESET):
        raise ValueError("Bad control")
    driver.experiment().panel(mode).stage().run(m, t.DIRECT)


def report():
    scores, changes = [], []
    for name, driver in DRIVERS.items():
        for mode in PANELS:
            stage = driver.experiment().panel(mode).stage()
            if not stage.marker(c.RESET, t.DIRECT).is_file():
                continue
            stage.checked(c.RESET, t.DIRECT)
            qs, base = entry.ledger.early.load_panel(mode)
            teacher = entry.ledger.teacher(mode)
            if list(qs) != list(teacher.s.study()[t.s.TEST]):
                raise ValueError("Mismatched teacher")
            docs = {
                "fit": base["fit"],
                **{m: stage.checked(m, t.DIRECT) for m in driver.d.ARMS},
            }
            if len({doc["tokens"] for doc in docs.values()}) != 1:
                raise ValueError("Changed prefix")
            kinds = {p.kind for p in qs}
            goal = entry.r.score(qs, teacher.checked(t.s.TEST)["rows"], kinds)
            result = {m: entry.r.score(qs, z["rows"], kinds) for m, z in docs.items()}
            focal = driver.d.MATCH
            for m, (stats, sets) in result.items():
                doc = docs[m]
                scores.append(
                    row(
                        name,
                        mode,
                        m,
                        *stats,
                        len(sets["answer"] & goal[1]["answer"]),
                        len(sets["reversal"] & goal[1]["reversal"]),
                        sum(v[2] for v in doc["rows"]),
                        f"{sum(doc['buffers'].values()):.2f}",
                        f"{doc['seconds']:.2f}",
                    )
                )
                if m != focal:
                    for unit, values in entry.r.movements(result, m, focal, goal):
                        if unit in ("answer", "reversal"):
                            changes.append(row(name, mode, m, focal, unit, *values))
    if not scores:
        return []
    return [
        "**How did the later-state fits perform on the earlier comparison families?** Fit is the unchanged compact file. Direct decoding uses 24 tokens. Kept and Pairs count shared teacher successes. Generation times exclude loading.",
        "",
        *table(
            "Fit/Draw/File/Asked/Valid/Correct/Right/Wrong/Both/Complete/Kept/Pairs/Tokens/MiB/Seconds",
            scores,
            3,
        ),
        "Paired movements on the 120B teacher’s successes.",
        "",
        *table(
            "Fit/Draw/From/To/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            changes,
            5,
        ),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
