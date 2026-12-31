"""Measure whether learning to look up missing evidence sacrifices earlier skills."""

from types import SimpleNamespace

import dense_polar_report as paired
import dense_search_trial as trial
from followups import row

run, fit = trial.driver(), trial.fit
t, station, protect = run.t, paired.station, paired.protect
parent = paired.experiment.driver(paired.training.LARGE)
START = "**Can two evidence signals improve independent search?**"


def compare(k, arm, metric, before, after, teacher):
    return row(
        k,
        arm,
        metric,
        len(before),
        len(after),
        len(after - before),
        len(before - after),
        len(teacher),
        len(teacher - after),
        len(after - teacher),
    )


def matched(k):
    previous = parent.stage(k)
    current = run.stage(k)
    changes = []
    for panel in t.PANELS:
        arms = [a for a in fit.ARMS if current.marker(k, a, panel).is_file()]
        if not arms or not previous.marker(k, fit.origin.PRODUCT, panel).is_file():
            continue
        targets = station.requests.contrast.teachers(panel)
        teacher = next(d for budget, d in targets.items() if str(budget) == "768")

        def measure(stage, arm, panel=panel):
            _, data, res = stage.checked(k, arm, panel)
            scores = {q: x[0] for q, x in station.requests.scores(panel, res).items()}
            if panel == t.TRANSFER:
                both, right, _ = protect.clutter.ends(data["catalog"])
                scores["two calls"], scores["two correct"] = both, right
            return scores

        before = measure(previous, fit.origin.PRODUCT)
        for arm in arms:
            for key, after in measure(current, arm).items():
                if key in teacher:
                    goal = teacher[key][0]
                    if panel == t.BOUND:
                        goal = {v for v in goal if v[0] >= 8}
                    changes.append(compare(k, arm, key, before[key], after, goal))
                else:
                    start = before[key]
                    changes.append(
                        row(
                            k,
                            arm,
                            key,
                            len(start),
                            len(after),
                            len(after - start),
                            len(start - after),
                            "—",
                            "—",
                            "—",
                        )
                    )
    panel = run.paired(True)
    reference = parent.paired(True)
    prior = k + "-" + fit.origin.PRODUCT
    if reference.marker(prior).is_file():
        for arm in fit.ARMS:
            key = k + "-" + arm
            if not panel.marker(key).is_file():
                continue
            before = reference.experiment().checked(prior)[2][t.FIRST]
            after = panel.experiment().checked(key)[2][t.FIRST]
            target = (
                parent.stations.stage()
                .experiment()
                .checked(run.check.TEACHER)[2]["768"]
            )
            for metric in ("solved", "conflict", "cited"):
                changes.append(
                    compare(
                        k,
                        arm,
                        "depth " + metric,
                        before[metric],
                        after[metric],
                        target[metric],
                    )
                )
    return changes


def report():
    edits, changes, controls = [], [], []
    for k in fit.FILES:
        if not fit.marker(k).is_file():
            continue
        doc = fit.checked(k)
        for arm, info in doc["edits"].items():
            edits.append(
                row(
                    k,
                    arm,
                    info["parameters"],
                    info["bytes"],
                    f"{doc['replay']:.6f}",
                    f"{doc['error']:.4f}",
                    f"{doc['scale']:.3f}",
                    info["hits"],
                    *(f"{info[q]:.6f}" for q in ("p99", "guard", "drift")),
                )
            )
        study = run.stage(k)
        changes.extend(matched(k))
        for p in t.PANELS:
            controls.extend(
                v.replace(
                    "after the tool correction", "after changing the search policy"
                )
                for v in station.requests.runs(p, study)
            )
        broad = paired.parent.isolated(station.actions)
        broad.request = SimpleNamespace(f=study.f, trial=study)
        controls.extend(
            v.replace(
                "after correcting tool choices", "after changing the search policy"
            )
            for v in broad.unrelated(study.stages()[1], True)
        )
    if not edits:
        return []
    lines = [
        START
        + " [Add five channels to the paired 120B comparison](ACTIVATIONS.md#can-a-second-edit-change-when-to-search-while-keeping-the-comparison). States combines card and measurement relevance. Classify learns the actions directly. Ask omits the boost to submission. Exchange swaps the two request outputs. Disabled leaves the channels displaced and silences their replacements. Revert restores Joint. Both decision scores get the same submission boost.",
        "",
        "Replay is the relative error in the original channel activations. Error is the maximum discrepancy in the four reconstructed action scores. Scale is the target increase. Fit counts estimated action types among the four opening scores on training histories using the new contribution alone on top of Joint. This omits displaced channels and the first edit. The 99th percentile and largest absolute increases or decreases cover 17 scores on 4,064 protected training histories. Drift covers the YES minus NO difference and 13 other scores across all fitting positions.",
        "",
        "| Layout | Rule | Parameters | Bytes | Replay | Error | Scale | Fit /384 | Earlier p99 | Earlier max | Drift |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *edits,
        "",
    ]
    if changes:
        lines.extend(
            [
                "Gained and Lost compare each file with the corresponding 120B paired product before the search edit. Missed and Extra compare with the teacher at 768 tokens. Two calls requires requesting the right card and then its measurement on the 96 two-call questions. Two correct also requires submitting the right decision with its evidence. These intermediate comparisons use the student's own tool histories.",
                "",
                "| File | Rule | Measure | Before | After | Gained | Lost | Teacher | Missed | Extra |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *changes,
                "",
            ]
        )
    comparison = paired.parent.isolated(station)
    comparison.run, comparison.fit = run, fit
    learned = paired.parent.isolated(paired.conditional)
    learned.run, learned.fit = run, fit
    if any(w.marker.is_file() for w in run.paired_jobs("depth")):
        detail = paired.parent.isolated(station.selectors)
        detail.trial = SimpleNamespace(
            stage=lambda: comparison.combined(True), t=t, TEACHER=run.check.TEACHER
        )
        lines.extend(detail.generated())
    return [
        *lines,
        *protect.searches((run,)),
        *controls,
        *learned.voltage("voltage"),
        *learned.voltage("reworded"),
        *(
            station.response.pair_table(comparison.combined(False))
            if any(w.marker.is_file() for w in run.paired_jobs("exhibits"))
            else []
        ),
    ]
