"""Audit the conditional native channels, complete replies and earlier decisions."""

from functools import cache
from types import SimpleNamespace

import dense_preserve_report as preserve
import dense_ready_audit as audit
import dense_ready_trial as run
import dense_station_report as station
from followups import row

fit, t = run.fit, run.t
START = "**What survived a gated comparison inside the feed-forward layer?**"


def voltage(name):
    test = run.panel(name)
    if not any(w.marker.is_file() for w in run.paired_jobs(name)):
        return []
    origin = run.PANELS[name].stage()
    wide = run.reference.NAME

    def source(key):
        return origin if key == wide else test

    @cache
    def checked(key):
        return source(key).experiment().checked(key)

    combined = SimpleNamespace(
        ARMS={wide: (fit.cap.WIDE, run.check.JOINT), **test.ARMS},
        marker=lambda key: source(key).marker(key),
        experiment=lambda: SimpleNamespace(checked=checked),
    )
    report = fit.cap.parent.isolated(station.selectors)
    report.trial = SimpleNamespace(
        stage=lambda: combined, t=t, TEACHER=run.check.TEACHER
    )
    lines = report.generated()
    label = "original" if name == "voltage" else "reworded"
    lines[0] = (
        f"**Voltage with the {label} instruction.** Count complete independently generated replies on the same 384 device questions, including both references."
    )
    lines[2] = lines[2].replace("Depth", "Voltage").replace("Stations", "Devices")
    return lines


def report():
    checks, estimates, controls = [], [], []
    for k in fit.FILES:
        if not audit.marker(k).is_file():
            continue
        doc = fit.checked(k)
        measured = audit.checked(k)
        checks.append(
            row(
                k,
                f"{doc['replay']:.6f}",
                *measured["pilot"],
                doc["ready"],
                doc["leak"],
                measured["open"],
            )
        )
        for arm in fit.RULES:
            edit = doc["edits"][arm]
            estimates.append(
                row(
                    k,
                    arm,
                    edit["parameters"],
                    edit["bytes"],
                    edit["fit"],
                    *(f"{edit[key]:.6f}" for key in ("p99", "guard", "drift")),
                    *audit.forecast.stats(measured["out"][arm]),
                )
            )
        study = run.stage(k)
        for panel in t.PANELS:
            controls.extend(
                line.replace(
                    "after the tool correction",
                    "after changing the comparison channels",
                )
                for line in station.requests.runs(panel, study)
            )
        broad = fit.cap.parent.isolated(station.actions)
        broad.request = SimpleNamespace(f=study.f, trial=study)
        controls.extend(
            v.replace(
                "after correcting tool choices",
                "after changing the comparison channels",
            )
            for v in broad.unrelated(study.stages()[1], True)
        )
    if not checks:
        return []
    comparison = fit.cap.parent.isolated(station)
    comparison.run, comparison.fit = run, fit
    comparison.joint_results = lambda test: []
    comparison.forecast = SimpleNamespace(
        marker=audit.marker, checked=lambda k: audit.checked(k)["out"]
    )
    return [
        START
        + " [Fit a switch and two signs](ACTIVATIONS.md#can-a-comparison-turn-itself-off-during-a-search) from reconstructed inputs to the last feed-forward layer. Replay reports relative error recreating the original channel activations on a fixed sample. Omit one fitting station at a time to predict the verdict directly, combine the direction with the relevant sign, or choose between two predicted signs before combining. The last three columns count positive readiness scores after quantization.",
        "",
        "| Layout | Replay | Direct /384 | Two signs /384 | Choose /384 | Fit open /384 | Earlier open /3776 | Test open /384 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *checks,
        "",
        "All five conditions use the same changed dense file. Product combines the two signs with readiness. Verdict predicts the answer with readiness. Always removes the readiness condition. Opposite reverses just the product. Silent disables the new outputs while retaining the cost of displacing the original channels. Revert restores the original model and adapter.",
        "",
        "Fit, the 99th percentile and maximum change in earlier margins, and the maximum other-token drift describe only the added contribution on training histories. The final four forecasts include removal of the original channels and use the reloaded quantized rows on the twelve evaluation stations. They predict YES versus NO alone.",
        "",
        "| Layout | Rule | Parameters | Bytes | Fit /384 | Earlier p99 | Earlier max | Drift | YES | Right /384 | Conflict /96 | Equal /96 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *estimates,
        "",
        *comparison.actual(),
        *preserve.searches((run,)),
        *controls,
        *voltage("voltage"),
        *voltage("reworded"),
        *(
            station.response.pair_table(comparison.combined(False))
            if any(w.marker.is_file() for w in run.paired_jobs("exhibits"))
            else []
        ),
    ]
