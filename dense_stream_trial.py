"""Independent search, reasoning and play with the identical physically narrowed students."""

import sys
from functools import cache
from pathlib import Path

import dense_recover_trial as previous
import dense_stream_load as load
from binding_portable import checksum
from dense_action_parent import isolated
from followups import row
from width_study import read

p = load.pack
c = p.c
t, h = previous.t, previous.h
TOOLS, THINK = previous.TOOLS, previous.THINK
START = "**What survived when we reduced the residual width?**"


def marker(k, task):
    if k not in p.ORDER or task not in (TOOLS, THINK):
        raise ValueError("Unknown width test")
    return p.ROOT / (k + "-" + task + ".json")


def config(k, task, inputs=None):
    marker(k, task)
    load.checked()
    src = t.config(c.PARENT, TOOLS)
    original = k in (p.BASE, p.RESET)
    weights = src if original else p.records()[k]
    args = (
        h.config(c.PARENT, inputs if inputs is not None else h.dataset())
        if task == THINK
        else src
    )
    return {
        **args,
        "driver": checksum(Path(__file__)),
        "protocol": checksum(Path(previous.__file__)),
        "role": "shared-width-" + k,
        "trial": task,
        "model": weights["model"],
        "adapter": weights["adapter"],
        "experiment": read(p.DONE)["digest"],
        "load": read(load.DONE)["digest"],
        "widths": [8448] * 26,
        "residual_width": p.FULL if original else p.WIDTH,
    }


@cache
def stage():
    m = isolated(previous)
    m.p, m.marker, m.config = p, marker, config
    return m


def compare(scores, reference, other):
    base = scores[p.BASE]
    if any(
        set(s) != set(base) for s in (reference, scores[other], scores[p.plan.PAIR])
    ):
        raise ValueError("Inconsistent skills")
    candidate = scores[p.plan.PAIR]
    diff = [len(base[q] - candidate[q]) - len(base[q] - scores[other][q]) for q in base]
    return all(v <= 0 for v in diff) and any(v < 0 for v in diff)


def report():
    if not marker(p.BASE, TOOLS).is_file():
        return []
    import dense_report

    gold = dense_report.teacher()[1]
    scores = {}
    rows, times = [], []
    inputs = None
    for task in (TOOLS, THINK):
        if task == THINK:
            if not marker(p.BASE, task).is_file():
                continue
            inputs = h.dataset()
            ref = h.checked(h.TEACHER, inputs)
            gold = {**gold, **ref}
        else:
            ref = gold
        for k in p.ORDER:
            if not marker(k, task).is_file():
                break
            result = stage().checked(k, task, inputs=inputs)
            if set(result) != set(ref):
                raise ValueError("Different skills")
            scores.setdefault(k, {}).update(result)
            before = scores[p.BASE]
            for q, x in result.items():
                rows.append(
                    row(
                        k,
                        q,
                        len(x),
                        len(x - before[q]),
                        len(before[q] - x),
                        len(ref[q]),
                        len(ref[q] - x),
                        len(x - ref[q]),
                    )
                )
            doc = read(marker(k, task))
            if task == TOOLS:
                doc = doc["data"]
                elapsed = sum(doc[t]["seconds"] for t in ("first", "second"))
            else:
                elapsed = sum(v for v, _ in doc["calls"])
            times.append(
                row(k, task, f"{sum(doc['buffers'].values()):.2f}", f"{elapsed:.2f}")
            )
    message = ""
    if marker(p.RESET, THINK).is_file():
        ok = all(compare(scores, gold, k) for k in (p.plan.RANDOM, p.plan.WORST))
        message = (
            "The selected cut "
            + ("beat" if ok else "did not beat")
            + " both distinct controls on preservation. The parent reproduced both tasks after rollback."
        )
    return [
        START
        + " [Autonomous trials with each saved configuration](ACTIVATIONS.md#can-we-narrow-the-shared-residual-while-keeping-every-head-and-feed-forward-channel). Search covers 192 episodes and reading 48 controls. Students get 24 tokens per action and the teacher 768. The familiar reasoning panel has sixteen pairs per skill and 24 games, with 768 tokens per turn. Unaided sums six skills. Gains and losses compare with the parent. Missed and extra compare with the teacher.",
        "",
        "| File | Skill | Solved | Gained | Lost | Teacher | Missed | Extra |",
        "|---|---|" + "---:|" * 6,
        *rows,
        "",
        (
            "Buffers measure allocated model and runtime memory. Time sums generation calls. "
            + message
        ).rstrip(),
        "",
        "| File | Panel | Buffers MiB | Seconds |",
        "|---|---|---:|---:|",
        *times,
        "",
    ]


def jobs():
    from campaign import Work

    yield from p.jobs()
    yield load.job()
    prev = load.DONE
    for task in (TOOLS, THINK):
        for k in p.ORDER:
            dependencies = [prev, p.DONE]
            if task == THINK:
                dependencies.extend((h.INPUTS, h.marker(h.TEACHER), marker(k, TOOLS)))
            if task == TOOLS and k == p.BASE:
                dependencies.append(t.marker(c.PARENT, TOOLS))
            dest = marker(k, task)
            yield Work(
                "stream-" + task + "-" + k,
                dest,
                (*c.d.job().command[:-2], "dense_stream_trial.py", k, task),
                tuple(dependencies),
            )
            prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(*sys.argv[1:])
