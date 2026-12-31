"""Replay identical catalogs and reasoning tasks with residual repairs on disk."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_stream_fold as fold
import dense_stream_trial as s
from binding_portable import checksum
from followups import row
from width_study import read

p = fold.p
BEFORE, RESTORE = "before", "restore"
ORDER = (*fold.EDITS, RESTORE)
START = "**Did predicting missing inputs restore completed decisions?**"


def marker(k, arm, task):
    prev = s.marker(k, task)
    if k not in fold.LAYOUTS:
        raise ValueError("Unknown cut")
    if arm == BEFORE:
        return prev
    if arm not in ORDER:
        raise ValueError("Unknown repair")
    return fold.ROOT / (task + "-" + k + "-" + arm + ".json")


def paths(k, arm):
    return p.paths(k) if arm in (BEFORE, RESTORE) else fold.paths(k, arm)


def verify(k, arm):
    info = p.verify(k)
    if arm not in (BEFORE, RESTORE):
        repaired = fold.checked(k)[arm]
        if repaired["model"] != info["model"]:
            raise ValueError("Unexpected model replacement")


def config(k, arm, task, inputs=None):
    marker(k, arm, task)
    cfg = s.config(k, task, inputs)
    if arm == BEFORE:
        return cfg
    if arm != RESTORE:
        weights = fold.checked(k)[arm]
        if cfg["model"] != weights["model"]:
            raise ValueError("Changed base")
        cfg.update(adapter=weights["adapter"])
    cfg.update(
        role=f"fold-{k}-{arm}",
        fold_trial=checksum(Path(__file__)),
        fold=read(fold.marker(k))["digest"],
        comparison=read(s.marker(k, task))["digest"],
    )
    return cfg


@cache
def stage(k):
    runner = s.isolated(s.previous)
    runner.p = SimpleNamespace(
        BASE=BEFORE,
        RESET=RESTORE,
        verify=lambda arm: verify(k, arm),
        paths=lambda arm: paths(k, arm),
    )
    runner.marker = lambda arm, task: marker(k, arm, task)
    runner.config = lambda arm, task, inputs=None: config(k, arm, task, inputs)
    native = runner.checked

    def checked(arm, task, file=None, inputs=None):
        if arm == BEFORE:
            return s.stage().checked(k, task, file, inputs)
        result = native(arm, task, file, inputs)
        if arm in (fold.ZERO, RESTORE):
            mode = "direct" if task == s.TOOLS else "reserve"
            src = read(s.marker(k, task))
            if s.t.replay(src, mode) != s.t.replay(
                read(file or marker(k, arm, task)), mode
            ):
                raise ValueError("Changed control outputs")
        return result

    runner.checked = checked
    return runner


def criterion(data):
    target = data[fold.recon.TRUE]
    old = data[BEFORE]
    return (
        len(target["search"]) >= len(old["search"]) + 12
        and all(
            len(target["search"]) > len(data[other]["search"])
            for other in (fold.recon.STATE, fold.recon.SHAM)
        )
        and not old["reading"] - target["reading"]
    )


def report():
    if not any(marker(k, fold.ZERO, s.TOOLS).is_file() for k in fold.LAYOUTS):
        return []
    import dense_report

    tools = dense_report.teacher()[1]
    rows, times, remarks = [], [], []
    for task in (s.TOOLS, s.THINK):
        if not any(marker(k, fold.ZERO, task).is_file() for k in fold.LAYOUTS):
            continue
        inputs = None if task == s.TOOLS else s.h.dataset()
        ref = tools if task == s.TOOLS else s.h.checked(s.h.TEACHER, inputs)
        parent = s.stage().checked(p.BASE, task, inputs=inputs)
        for k in fold.LAYOUTS:
            if not marker(k, fold.ZERO, task).is_file():
                continue
            scores = {}
            for arm in (BEFORE, *ORDER):
                dest = marker(k, arm, task)
                if not dest.is_file():
                    break
                scores[arm] = hits = stage(k).checked(arm, task, inputs=inputs)
                for skill, x in hits.items():
                    old = scores[BEFORE][skill]
                    rows.append(
                        row(
                            k,
                            arm,
                            skill,
                            len(x),
                            len(x - old),
                            len(old - x),
                            len(parent[skill] - x),
                            len(ref[skill]),
                            len(ref[skill] - x),
                            len(x - ref[skill]),
                        )
                    )
                doc = read(dest)
                if task == s.TOOLS:
                    doc = doc["data"]
                    elapsed = sum(doc[q]["seconds"] for q in ("first", "second"))
                else:
                    elapsed = sum(seconds for seconds, _ in doc["calls"])
                times.append(
                    row(
                        k,
                        arm,
                        task,
                        f"{sum(doc['buffers'].values()):.2f}",
                        f"{elapsed:.2f}",
                    )
                )
            if task == s.TOOLS and RESTORE in scores:
                remarks.append(
                    f"{k} "
                    + ("passed" if criterion(scores) else "failed")
                    + " the search repair check."
                )
    return [
        START
        + " [Independent behavior after the rank-eight edit](ACTIVATIONS.md#can-a-prediction-of-the-missing-coordinates-be-folded-into-the-smaller-weights). Gained and Lost compare with Before, the unmodified smaller file. Parent lost counts successes missing from the 3.25B parent. Missed and Extra compare with the teacher. Tools and reasoning use the same panels as the original cut.",
        "",
        "| Cut | Fit | Skill | Solved | Gained | Lost | Parent lost | Teacher | Missed | Extra |",
        "|---|---|---|" + "---:|" * 7,
        *rows,
        "",
        (
            "Buffers are runtime allocations and seconds sum generation calls. "
            + " ".join(remarks)
        ).rstrip(),
        "",
        "| Cut | Fit | Panel | Buffers MiB | Seconds |",
        "|---|---|---|---:|---:|",
        *times,
        "",
    ]


def jobs():
    from campaign import Work

    yield from fold.jobs()
    for task in (s.TOOLS, s.THINK):
        for arm in ORDER:
            for k in fold.LAYOUTS:
                needs = [fold.marker(k), s.marker(k, task), s.marker(p.RESET, task)]
                if arm != fold.ZERO:
                    needs.append(marker(k, fold.ZERO, task))
                if task == s.THINK:
                    needs.extend((marker(k, arm, s.TOOLS), marker(k, RESTORE, s.TOOLS)))
                if arm == RESTORE:
                    needs.extend(marker(k, m, task) for m in fold.EDITS[1:])
                yield Work(
                    "stream-fold-" + task + "-" + k + "-" + arm,
                    marker(k, arm, task),
                    (
                        *s.c.d.job().command[:-2],
                        "dense_stream_fold_trial.py",
                        k,
                        arm,
                        task,
                    ),
                    tuple(dict.fromkeys(needs)),
                )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        key, name, task = sys.argv[1:]
        stage(key).checked(BEFORE, task)
        stage(key).run(name, task)
