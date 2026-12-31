"""Test whether a more accurate attention fit survives independent generation."""

import sys
from functools import cache
from pathlib import Path

import dense_value_ranks as ranks
import dense_value_trial as trial
from binding_portable import checksum
from dense_curve_pack_report import costs
from followups import row
from width_study import read

prior = trial.fit
lesson = trial.lesson
clone = trial.base.pack.parts.fresh.clone
RANK = 16
FULL, CENTER, SWAP, ZERO = ARMS = prior.FULL, prior.CENTER, "exchanged", prior.ZERO
ORDER = (ZERO, FULL, CENTER, SWAP, trial.RESET)
SMALL = "four"
SCRIPT = "dense_value_sixteen.py"


def folder(k):
    return lesson.root(k) / "sixteen"


def targets(y):
    if y.ndim != 3 or y.shape[1] != 7 or y[:, 6].any():
        raise ValueError("Unexpected pair or guard")
    center, exchanged = y.copy(), y.copy()
    center[:, :3] = 0
    exchanged[:, :3] *= -1
    return {FULL: y, CENTER: center, SWAP: exchanged}


def fit(k):
    import numpy as np

    _, absolute = prior.features(k)
    lengths = [v[0] - v[1] for v in lesson.base.prompts("first")]
    updates = {arm: {} for arm in ARMS}
    errors = {arm: [] for arm in ARMS[:-1]}
    for i in range(lesson.L):
        _, x, y = prior.unpack(absolute[:, i], lengths, True)
        for key, (a, b, ratio) in prior.regression(x, targets(y), RANK).items():
            prefix = f"blk.{i + 1}.attn_v.weight.lora_"
            updates[key][prefix + "a"] = a
            updates[key][prefix + "b"] = b
            errors[key].append(ratio)
        print("Verified layer", i + 1, flush=True)
    updates[ZERO] = {n: np.zeros_like(v) for n, v in updates[FULL].items()}
    return updates, errors


def config(k):
    if not ranks.verify(k)["decision"][1]:
        raise ValueError("Larger fit failed its validation gate")
    return {
        **prior.config(k),
        "decision": read(ranks.marker(k))["digest"],
        "study16": checksum(Path(__file__)),
        "rank": RANK,
    }


@cache
def writer():
    m = clone(prior)
    m.ARMS = ARMS
    m.K = RANK
    m.PARAMS = RANK * lesson.L * (lesson.H + lesson.D)
    m.config, m.fit = config, fit
    m.path = lambda k, arm: folder(k) / (arm + ".gguf")
    m.done = lambda k: folder(k) / "adapters.json"
    return m


def marker(k, arm):
    if arm in (trial.initial(k), trial.TEACHER):
        return trial.marker(k, arm)
    if arm == SMALL:
        return trial.marker(k, prior.FULL)
    if arm not in ORDER:
        raise ValueError("Unknown rank test")
    return folder(k) / ("answers-" + arm + ".json")


@cache
def experiment():
    m = clone(trial)
    m.fit, m.marker, m.ORDER = writer(), marker, ORDER
    return m


def passes(start, small, scores):
    v = scores[FULL]
    return (
        all(
            len(v["conflict"]) >= 12 + len(ctrl["conflict"])
            for ctrl in (small, scores[CENTER], scores[SWAP], scores[ZERO])
        )
        and trial.improvements(small["conflict"], v["conflict"]) >= 8
        and not (start["agreement"] | small["agreement"]) - v["agreement"]
    )


def report():
    rows, times, text = [], [], []
    for k in lesson.layout.FILES:
        if not any(marker(k, m).is_file() for m in ORDER):
            continue
        teacher = trial.panel.stage().experiment().checked(trial.TEACHER)[2]
        start = trial.initial(k)
        scores = {}
        for m in (start, SMALL, *ORDER):
            if not marker(k, m).is_file():
                continue
            if m == SMALL:
                cfg, data, hits = trial.stage(k).checked(prior.FULL)
            else:
                cfg, data, hits = experiment().stage(k).checked(m)
            scores[m] = hit = hits["first"]
            old = scores[start]
            rows.append(
                row(
                    k,
                    m,
                    *(
                        len(hit[q])
                        for q in (
                            "valid",
                            "correct",
                            "cited",
                            "solved",
                            "conflict",
                            "agreement",
                        )
                    ),
                    trial.improvements(scores[SMALL]["conflict"], hit["conflict"])
                    if m != start
                    else "—",
                    len(hit["solved"] - old["solved"]),
                    *(
                        len(x["solved"] - hit["solved"])
                        for x in (old, teacher["24"], teacher["768"])
                    ),
                )
            )
            times.extend(costs(k + "/" + m, cfg, data))
        if all(m in scores for m in ORDER):
            result = (
                "passed" if passes(scores[start], scores[SMALL], scores) else "failed"
            )
            text.append(f"{k} {result} the larger fit check.")
    if not rows:
        return []
    return [
        "**Does a lower activation error help a student acting alone?** [Rank sixteen on 25 layers](ACTIVATIONS.md#does-a-closer-fit-to-attention-values-restore-decisions). Four uses the earlier rank. Exchanged reverses just the target differences. Up compares complete conflict pairs with four across twelve stations. Gains and losses compare all 384 replies with the original. The two teacher columns count misses.",
        "",
        "| Layout | File | Valid | Correct | Cited | Solved | Conflict | Equal | Up | Gained | Lost | Missed 24 | Missed 768 |",
        "|---|---|" + "---:|" * 11,
        *rows,
        "",
        ("One timing includes 768 prompts. " + " ".join(text)).rstrip(),
        "",
        "| File | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|" + "---:|" * 5,
        *times,
        "",
    ]


def jobs():
    from campaign import Work

    for k in lesson.layout.FILES:
        yield Work(
            "value-sixteen-fit-" + k,
            writer().done(k),
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--value-sixteen",
                k,
            ),
            (lesson.marker(k), ranks.marker(k), marker(k, SMALL)),
        )
    for arm in ORDER:
        for k in lesson.layout.FILES:
            needs = [
                writer().done(k),
                marker(k, trial.initial(k)),
                marker(k, SMALL),
                marker(k, trial.TEACHER),
                trial.base.baseline.runner.e.BUILD,
            ]
            if arm != ZERO:
                needs.append(marker(k, ZERO))
            if arm == trial.RESET:
                needs.extend(marker(k, m) for m in ARMS[:-1])
            yield Work(
                "value-sixteen-" + k + "-" + arm,
                marker(k, arm),
                (*lesson.cap.d.CMD[:-1], SCRIPT, k, arm),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        key = sys.argv[1]
        if len(sys.argv) == 2:
            folder(key).mkdir(exist_ok=True, parents=True)
            writer().prepare(key)
        else:
            experiment().stage(key).run(sys.argv[2])
