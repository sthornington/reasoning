"""Frozen weight transfer to comparisons with reversed operands and changed wording."""

import sys
from functools import cache
from pathlib import Path

import dense_rotation_trial as rotation
import dense_value_trial as trial
from binding_portable import checksum
from followups import row
from width_study import read

fit = trial.fit
teacher = trial.TEACHER
panel = rotation.panel(rotation.UNSEEN)
cases = panel.cases
JOINT = "joint"
ORDER = (JOINT, fit.FULL, fit.CENTER, fit.SHAM, fit.ZERO)
START = "**Do the reloaded value edits follow both operand orders?**"


def marker(k, arm):
    if arm == teacher:
        return panel.marker(teacher)
    if arm not in ORDER:
        raise ValueError("Unknown order arm")
    return trial.lesson.root(k) / ("order-" + arm + ".json")


def setup(k, arm):
    if arm not in ORDER:
        raise ValueError("Invalid export")
    name = trial.initial(k) if arm == JOINT else arm
    cfg, files = trial.setup(k, name)
    cfg.update(
        arm=arm,
        owner=JOINT if arm == fit.ZERO else arm,
        cases=cases.cfg(),
        tokens=read(cases.READY)["digest"],
        order_transfer=checksum(Path(__file__)),
        value_source=read(trial.marker(k, name))["digest"],
    )
    prior = read(trial.marker(k, name))["config"]
    if any(cfg[a] != prior[a] for a in ("parameters", "model", "adapter", "bytes")):
        raise ValueError("Changed weights")
    return cfg, files


@cache
def stage(k):
    work = trial.base.pack.parts.fresh.clone(trial.base.baseline.runner)
    work.cases = cases
    work.ORDER = ORDER
    work.marker = lambda arm: marker(k, arm)
    work.setup = lambda arm: setup(k, arm)
    return work


def split(solved):
    return [sum(bool(i & 2) == q for i in solved) for q in (False, True)]


def passed(scores):
    old, new = scores[JOINT], scores[fit.FULL]
    return (
        len(new["quartets"]) >= len(old["quartets"]) + 12
        and len(new["quartets"]) > len(scores[fit.SHAM]["quartets"])
        and all(
            b > a
            for a, b in zip(split(old["solved"]), split(new["solved"]), strict=True)
        )
    )


def report():
    rows = []
    conclusions = []
    timing = []
    for k in trial.lesson.layout.FILES:
        if not marker(k, JOINT).is_file():
            continue
        results = {}
        refs = panel.experiment().checked(teacher)[2]
        for arm in ORDER:
            if not marker(k, arm).is_file():
                continue
            cfg, data, hit = stage(k).checked(arm)
            results[arm] = v = hit["first"]
            rows.append(
                row(
                    k,
                    arm,
                    *(len(v[q]) for q in ("valid", "correct", "cited", "solved")),
                    *split(v["solved"]),
                    *(len(v[q]) for q in ("signs", "quartets", "both")),
                    *(
                        len(x["solved"] - v["solved"])
                        for x in (results[JOINT], refs["24"], refs["768"])
                    ),
                )
            )
            timing.extend(trial.costs(k + "/" + arm, cfg, data))
        if len(results) == len(ORDER):
            result = "passed" if passed(results) else "failed"
            conclusions.append(f"{k} {result} the operand test.")
    if not rows:
        return []
    return [
        START
        + " [Apply the exact same weights to another panel](ACTIVATIONS.md#can-the-independent-value-edit-handle-reversed-questions). Score 384 complete answers. Normal and reversed have 192 cases each. Signs and Full require four correct verdicts or four fully correct replies per quartet. Eight requires both choices of month. Lost compares with Joint. Missed compares with the 120B teacher.",
        "",
        "| Layout | Adapter | Valid | Verdict | Cited | Solved | Normal | Reversed | Signs | Full | Eight | Lost | Missed 24 | Missed 768 |",
        "|---|---|" + "---:|" * 12,
        *rows,
        "",
        "Timing covers all 384 attempts per order. Buffers are in MiB. "
        + " ".join(conclusions),
        "",
        "| File | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|" + "---:|" * 5,
        *timing,
        "",
    ]


def jobs():
    from campaign import Work

    for arm in ORDER:
        for k in trial.lesson.layout.FILES:
            name = trial.initial(k) if arm == JOINT else arm
            needs = [
                trial.marker(k, name),
                marker(k, teacher),
                cases.READY,
                trial.base.baseline.runner.e.BUILD,
            ]
            if arm != JOINT:
                needs.append(marker(k, JOINT))
            if arm == fit.ZERO:
                needs.extend(marker(k, v) for v in ORDER[1:-1])
            yield Work(
                "value-order-" + k + "-" + arm,
                marker(k, arm),
                (*trial.lesson.cap.d.CMD[:-1], "dense_value_order.py", k, arm),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage(sys.argv[1]).run(sys.argv[2])
