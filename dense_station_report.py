"""Audit the transfer from fitted decisions to complete replies and earlier tasks."""

from functools import cache
from types import SimpleNamespace

import dense_action_report as actions
import dense_battery_trial as battery
import dense_request_report as requests
import dense_response_report as response
import dense_selector_report as selectors
import dense_station_forecast as forecast
import dense_station_trial as run
from followups import row

fit, t = run.fit, run.t
START = "**Can a fixed-size edit put the comparison into the answer?**"


def combined(depth):
    test = run.paired(depth)
    wide = run.reference.NAME
    original = run.stations.stage() if depth else run.reference.donor()

    def source(name):
        return original if name == wide else test

    @cache
    def checked(name):
        return source(name).experiment().checked(name)

    return SimpleNamespace(
        ARMS={wide: (fit.cap.WIDE, run.check.JOINT), **test.ARMS},
        experiment=lambda: SimpleNamespace(checked=checked),
        marker=lambda name: source(name).marker(name),
    )


def by_station(before, after):
    if any(i < fit.cases.HALF or i >= fit.cases.N for i in before | after):
        raise ValueError("Wrong station split")
    changes = []
    for start in range(fit.cases.HALF, fit.cases.N, 32):
        group = set(range(start, start + 32))
        changes.append(len(group & after) - len(group & before))
    if sum(changes) != len(after) - len(before):
        raise ValueError("Unmatched items")
    return sum(v > 0 for v in changes), changes.count(0), sum(v < 0 for v in changes)


def overlap(reference, direct, distilled):
    # These disjoint cells preserve the distinction between total successes
    # and successes on the same cases as the donor.
    cells = [
        len(direct & distilled & reference),
        len((direct - distilled) & reference),
        len((distilled - direct) & reference),
        len(reference - (direct | distilled)),
    ]
    if sum(cells) != len(reference):
        raise ValueError("Missing reference successes")
    return [len(reference), *cells, len(direct - reference), len(distilled - reference)]


def joint_results(test):
    rows = []
    ex = test.experiment()
    if not test.marker(run.reference.NAME).is_file():
        return []
    donor = ex.checked(run.reference.NAME)[2][t.FIRST]
    for k in fit.FILES:
        names = [f"{k}-{a}" for a in (fit.DIRECT, fit.DONOR)]
        if not all(test.marker(v).is_file() for v in names):
            continue
        labels, transfer = [ex.checked(v)[2][t.FIRST] for v in names]
        for key in ("solved", "conflict", "stable"):
            rows.append(row(k, key, *overlap(donor[key], labels[key], transfer[key])))
    if not rows:
        return []
    return [
        "**Which of Wide’s successes survived each way of learning?** Divide Wide's correct responses or pairs into four groups. Both, Direct only, Distill only and Neither are disjoint. Extra counts all successes outside Wide's set for each edit separately.",
        "",
        "| Layout | Measure | Wide | Both | Direct only | Distill only | Neither | Direct extra | Distill extra |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def actual():
    test = combined(True)
    compare, stations = [], []
    for name, (k, arm) in test.ARMS.items():
        if not test.marker(name).is_file() or arm == run.check.JOINT:
            continue
        ex = test.experiment()
        base = ex.checked(f"{k}-{run.check.JOINT}")[2][t.FIRST]
        _, data, results = ex.checked(name)
        current = results[t.FIRST]
        changes = []
        for key in ("solved", "conflict", "cited", "stable"):
            changes.extend(
                (len(current[key] - base[key]), len(base[key] - current[key]))
            )
        same = "—"
        if arm != fit.RESET and forecast.marker(k).is_file():
            signs = forecast.checked(k)[arm]
            records = data["trials"][t.FIRST]["rows"][fit.cases.HALF :]
            same = sum(
                pred != 0
                and bool(text.split())
                and text.split()[0] == ("YES" if pred > 0 else "NO")
                for pred, (text, _, _) in zip(signs, records, strict=True)
            )
        compare.append(row(name, *changes, same))
        for key in ("solved", "conflict", "cited"):
            stations.append(row(name, key, *by_station(base[key], current[key])))
    if not compare:
        return []
    report = fit.cap.parent.isolated(selectors)
    report.trial = SimpleNamespace(stage=lambda: test, t=t, TEACHER=run.check.TEACHER)
    return [
        "**Changes from Joint after installing the edit.** Compare each result with the original file on the same layout. Last column counts agreement of the first generated word with the predicted verdict. Missing or different first words count against agreement.",
        "",
        "| File | Gained | Lost | Conflict gained | Conflict lost | Citations gained | Citations lost | Stable gained | Stable lost | Forecast same /384 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *compare,
        "",
        "Count the twelve evaluation stations separately. Each comparison uses all 32 related questions or the eight conflicting pairs within a station. Better and Worse compare totals for the edited file with Joint on that station.",
        "",
        "| File | Measure | Better | Tied | Worse |",
        "|---|---|---:|---:|---:|",
        *stations,
        "",
        *report.generated(),
        *joint_results(test),
    ]


def battery_results():
    if not any(battery.stage().marker(name).is_file() for name in battery.stage().ARMS):
        return []
    scorer = fit.cap.parent.isolated(selectors)
    scorer.trial = battery
    lines = scorer.generated()
    if not lines[0].startswith(
        "**Complete independent submissions for the water depth test."
    ):
        raise ValueError("Different generation summary")
    lines[0] = (
        "**Does the frozen adapter transfer to voltage reports?** [Use twelve new devices](ACTIVATIONS.md#does-the-fixed-edit-work-on-a-different-measurement) and score all 384 prompts. Each device provides eight conflicting pairs, eight equal pairs and sixteen changes to the irrelevant value. Count complete replies with both citations in every pair. Charge both orders separately."
    )
    lines[2] = lines[2].replace("Depth", "Voltage").replace("Stations", "Devices")
    return lines


def report():
    fits, estimates, controls = [], [], []
    for k in fit.FILES:
        if not fit.marker(k).is_file():
            continue
        doc = fit.checked(k)
        pred = forecast.checked(k) if forecast.marker(k).is_file() else {}
        for arm in fit.RULES:
            entry = doc["edits"][arm]
            fits.append(
                row(
                    k,
                    arm,
                    entry["parameters"],
                    entry["bytes"],
                    entry["right"],
                    *(
                        f"{entry[q]:.6f}"
                        for q in ("guard", "drift", "rounding", "rmse")
                    ),
                )
            )
            if pred:
                estimates.append(row(k, arm, *forecast.stats(pred[arm])))
        study = run.stage(k)
        for panel in t.PANELS:
            controls.extend(
                v.replace(
                    "after the tool correction", "after installing the station edit"
                )
                for v in requests.runs(panel, study)
            )
        broad = fit.cap.parent.isolated(actions)
        broad.request = SimpleNamespace(f=study.f, trial=study)
        controls.extend(
            v.replace(
                "after correcting tool choices", "after installing the station edit"
            )
            for v in broad.unrelated(study.stages()[1], True)
        )
    if not fits:
        return []
    output = [
        START
        + " [Fit on the first twelve stations](ACTIVATIONS.md#does-programming-the-station-decision-into-the-adapter-recover-complete-answers). Direct targets a margin of three in favor of the correct verdict. Distill copies Wide's verdict margin. Wrong-month targets the verdict for the other month. Offset removes the original mean. Revert reloads the original adapter. Guard measures the largest predicted change on earlier protected histories. Drift covers other measured tokens. Rounding and RMSE measure factor rounding and the error in the requested shift.",
        "",
        "| Layout | Rule | Parameters | Bytes | Fit signs /384 | Guard | Drift | Rounding | RMSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *fits,
        "",
    ]
    if estimates:
        output.extend(
            [
                "**Forecast from the exported weights.** Reapply the two serialized rank terms to the original features from the other twelve stations. Count only the sign of YES minus NO. Other tokens could still win. No replies were generated in this calculation.",
                "",
                "| Layout | Rule | YES | Right /384 | Conflict /96 | Equal /96 |",
                "|---|---|---:|---:|---:|---:|",
                *estimates,
                "",
            ]
        )
    output.extend(actual())
    output.extend(battery_results())
    output.extend(controls)
    if any(w.marker.is_file() for w in run.paired_jobs(False)):
        output.extend(response.pair_table(combined(False)))
    return output
