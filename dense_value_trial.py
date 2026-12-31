"""Reload each value edit without the larger model and score entire responses."""

import sys
from functools import cache
from pathlib import Path

import dense_value_write as fit
from binding_portable import checksum
from dense_curve_pack_report import costs
from followups import row
from width_study import read

lesson = fit.lesson
base = lesson.base
panel = base.panel
TEACHER = panel.TEACHER
RESET = "restore"
ORDER = (fit.ZERO, *fit.ARMS[:-1], RESET)
START = "**Can one saved student use the attention change on its own?**"


def initial(k):
    return k + "-" + panel.JOINT


def marker(k, arm):
    if arm in (TEACHER, initial(k)):
        return panel.stage().marker(arm)
    if arm not in ORDER:
        raise ValueError("Unknown weight edit")
    return lesson.root(k) / ("answers-" + arm + ".json")


def setup(k, arm):
    start = initial(k)
    cfg, files = panel.stage().experiment().setup(start)
    if arm == start:
        return cfg, files
    if arm not in ORDER:
        raise ValueError("Unknown test")
    info = fit.verified(k)
    if (
        info["adapter"] != cfg["adapter"]
        or cfg["parameters"] + fit.PARAMS != info["parameters"]
        or read(lesson.marker(k))["config"]["panel"]["files"][1]
        != [cfg["model"], cfg["adapter"]]
    ):
        raise ValueError("Mismatched deployment")
    if arm != RESET:
        files = (files[0], fit.path(k, arm))
        cfg.update(
            adapter=info["files"][arm],
            parameters=info["parameters"],
            bytes=info["bytes"],
        )
    if sum(f.stat().st_size for f in files) != cfg["bytes"]:
        raise ValueError("Incorrect file size")
    cfg.update(
        value_trial=checksum(Path(__file__)),
        fit=read(fit.done(k))["digest"],
        arm=arm,
        owner=start if arm in (RESET, fit.ZERO) else arm,
    )
    return cfg, files


@cache
def stage(k):
    work = base.pack.parts.fresh.clone(base.baseline.runner)
    work.cases = panel.cases
    work.ORDER = (initial(k), *ORDER)
    work.marker = lambda arm: marker(k, arm)
    work.setup = lambda arm: setup(k, arm)
    return work


def improvements(old, new):
    return sum(
        len({i for i in new if i // 32 == j}) > len({i for i in old if i // 32 == j})
        for j in range(12, 24)
    )


def passes(name, results):
    other = [v for k, v in results.items() if k != fit.FULL]
    v = results[fit.FULL]
    old = results[name]
    return (
        len(v["conflict"]) >= 12 + len(old["conflict"])
        and improvements(old["conflict"], v["conflict"]) >= 8
        and not old["agreement"] - v["agreement"]
        and all(len(v["conflict"]) > len(control["conflict"]) for control in other)
    )


def report():
    rows = []
    timings = []
    verdicts = []
    for k in lesson.layout.FILES:
        if not any(marker(k, m).is_file() for m in ORDER):
            continue
        ref = panel.stage().experiment().checked(TEACHER)[2]
        start = initial(k)
        scores = {}
        for name in (start, *ORDER):
            if not marker(k, name).is_file():
                continue
            cfg, data, hit = stage(k).checked(name)
            scores[name] = v = hit["first"]
            old = scores[start]
            rows.append(
                row(
                    k,
                    name,
                    *(
                        len(v[h])
                        for h in (
                            "valid",
                            "correct",
                            "cited",
                            "solved",
                            "conflict",
                            "agreement",
                        )
                    ),
                    improvements(old["conflict"], v["conflict"]),
                    len(v["solved"] - old["solved"]),
                    *(
                        len(b["solved"] - v["solved"])
                        for b in (old, ref["24"], ref["768"])
                    ),
                )
            )
            timings.extend(costs(k + "/" + name, cfg, data))
        if all(m in scores for m in ORDER):
            passed = "passed" if passes(start, scores) else "failed"
            verdicts.append(f"{k} {passed} the full transfer test.")
    if not rows:
        return []
    return [
        START
        + " [One exported adapter per file](ACTIVATIONS.md#can-a-single-student-learn-the-change-and-the-shared-context). Fitting uses only the first twelve stations. Counts cover 384 replies on the other twelve stations. Conflict and Equal require two complete answers out of 96 pairs each. Up counts stations with more conflict pairs solved. Gains and losses compare individual answers with the original. Missed 24 and 768 count lost teacher successes. Zero and restore must reproduce every original answer in both orders.",
        "",
        "| Layout | File | Valid | Correct | Cited | Solved | Conflict | Equal | Up | Gained | Lost | Missed 24 | Missed 768 |",
        "|---|---|" + "---:|" * 11,
        *rows,
        "",
        "Each timing covers all 768 prompts in one order. Buffers include model, adapter, cache and compute allocations. "
        + " ".join(verdicts),
        "",
        "| File | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|" + "---:|" * 5,
        *timings,
        "",
    ]


def jobs():
    from campaign import Work

    for arm in ORDER:
        for k in lesson.layout.FILES:
            needs = [
                fit.done(k),
                marker(k, initial(k)),
                marker(k, TEACHER),
                base.baseline.runner.e.BUILD,
            ]
            if arm == RESET:
                needs.extend(marker(k, m) for m in ORDER[:-1])
            yield Work(
                "value-trial-" + k + "-" + arm,
                marker(k, arm),
                (*lesson.cap.d.CMD[:-1], "dense_value_trial.py", k, arm),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage(sys.argv[1]).run(sys.argv[2])
