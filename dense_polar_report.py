"""Compare paired-response transfer from Wide Joint and the deliberating teacher."""

from types import SimpleNamespace

import dense_polar_trial as experiment
import dense_preserve_report as protect
import dense_ready_report as conditional
import dense_station_report as station
from followups import row

training, ready = experiment.training, experiment.ready
t, parent = ready.t, training.cap.parent
START = "**Can a smaller file learn the signs from paired donor replies?**"


def changes(before, after, reference):
    return [
        len(after),
        len(after - before),
        len(before - after),
        len(reference - after),
        len(after - reference),
    ]


def audit_pairs(labels, truth):
    if len(labels) != len(truth) or len(labels) % 4 or not labels:
        raise ValueError("Wrong audit split")
    kept, right = {}, set()
    for i, v in enumerate(labels):
        if i & 2:
            continue
        if (
            labels[i ^ 2] != -v
            or truth[i ^ 2] != -truth[i]
            or v not in (-1, 0, 1)
            or abs(truth[i]) != 1
        ):
            raise ValueError("Unmatched audit")
        if v:
            kept[i] = v
            if v == truth[i]:
                right.add(i)
    return kept, right


def supervision():
    totals, paired, extra = [], {}, []
    truth = [1 if q["gold"] == "YES" else -1 for q in training.cases.cases()][
        : training.n
    ]
    for source in training.SOURCES:
        fit = training.family(source)
        if not all(fit.marker(k).is_file() for k in fit.FILES):
            continue
        outputs = training.trial.stage().experiment().checked(training.donor(source))[1]
        order = t.FIRST if source == training.SMALL else "768"
        rows = outputs["trials"][order]["rows"][: training.n]
        raw = []
        for answer, _, done in rows:
            action, content = training.parser.action(answer, done)
            raw.append(
                {"YES": 1, "NO": -1}[content.split()[0]] if action == "answer" else 0
            )
        targets = [v[-1] for v in training.signs(source)]
        kept, correct = audit_pairs(targets, truth)
        paired[source] = kept
        before = sum(a == b for a, b in zip(raw, truth, strict=True))
        discarded = sum(
            a == b and not label
            for a, b, label in zip(raw, truth, targets, strict=True)
        )
        if discarded + 2 * len(correct) != before:
            raise ValueError("Sign accounting error")
        label = "Wide" if source == training.SMALL else "120B"
        totals.append(
            row(
                label,
                before,
                len(kept),
                len(correct),
                len(kept) - len(correct),
                discarded,
            )
        )
    if len(paired) == 2:
        small, large = (paired[k] for k in training.SOURCES)
        common = small.keys() & large.keys()
        disagree = sum(small[i] != large[i] for i in common)
        extra = [
            f"Both donors retained {len(common)} pairs and disagreed on {disagree} of them. Wide alone supplied {len(small) - len(common)} pairs. The 120B donor alone supplied {len(large) - len(common)}. Both discarded {training.n // 2 - len(small.keys() | large.keys())}.",
            "",
        ]
    if not totals:
        return []
    return [
        "**Which verdicts supplied the training signal?** [Audit only after fitting](ACTIVATIONS.md#what-can-a-larger-donor-add-to-the-paired-replies). Original counts correct verdicts in valid replies. Each retained pair supplies two decisions. A reversed pair has both signs wrong. Discarded correct counts individual correct verdicts excluded along with their partners. No evaluation prompt is included.",
        "",
        "| Donor | Original /384 | Pairs kept /192 | Pairs right | Pairs reversed | Discarded correct |",
        "|---|---:|---:|---:|---:|---:|",
        *totals,
        "",
        *extra,
    ]


def report_source(source):
    run = experiment.driver(source)
    fit = run.fit
    if not any(fit.marker(k).is_file() for k in fit.FILES):
        return []
    donor = training.donor(source)
    run.stations.stage().experiment().checked(donor)
    labels = training.signs(source)
    used = sum(v[-1] != 0 for v in labels)
    if not used or used % 2:
        raise ValueError("Unpaired donor answers")
    comparison = parent.isolated(station)
    comparison.run, comparison.fit = run, fit
    test = comparison.combined(True)
    learned = parent.isolated(conditional)
    learned.run = run
    estimates, paired, controls = [], [], []
    for k in fit.FILES:
        if not fit.marker(k).is_file():
            continue
        data = fit.checked(k)
        baseline = ready.fit.checked(k) if ready.fit.marker(k).is_file() else None
        study = run.stage(k)
        for arm in fit.RULES:
            rec = data["edits"][arm]
            if rec["fit"] > used:
                raise ValueError("An excluded prompt was counted")
            equal = "—"
            if baseline:
                equal = (
                    "yes"
                    if all(
                        rec[q] == baseline["edits"][arm][q]
                        for q in ("model", "adapter")
                    )
                    else "no"
                )
            estimates.append(
                row(
                    k,
                    arm,
                    used,
                    rec["fit"],
                    equal,
                    rec["parameters"],
                    rec["bytes"],
                    f"{rec['guard']:.6f}",
                )
            )
        for arm in fit.ARMS:
            name = f"{k}-{arm}"
            if not test.marker(name).is_file():
                continue
            checked = test.experiment().checked
            original = checked(k + "-" + ready.check.JOINT)[2][t.FIRST]
            now = checked(name)[2][t.FIRST]
            supervised = ready.paired(True)
            ref = supervised.experiment().checked(k + "-" + fit.PRODUCT)[2][t.FIRST]
            for task in ("solved", "conflict", "cited"):
                paired.append(
                    row(k, arm, task, *changes(original[task], now[task], ref[task]))
                )
        for panel in t.PANELS:
            controls.extend(
                line.replace(
                    "after the tool correction", "after learning from paired replies"
                )
                for line in station.requests.runs(panel, study)
            )
        broad = parent.isolated(station.actions)
        broad.request = SimpleNamespace(f=study.f, trial=study)
        controls.extend(
            v.replace(
                "after correcting tool choices", "after learning from paired replies"
            )
            for v in broad.unrelated(study.stages()[1], True)
        )
    donor_name = (
        "3.25B Wide Joint"
        if source == training.SMALL
        else "120B with a 768-token budget"
    )
    lines = [
        f"**Donor used for this section is {donor_name}.** Retained {used // 2} of 192 training pairs. Fit counts agreement with donor verdicts on those rows using the added contribution. Identical compares both files byte for byte by digest with the corresponding supervised intervention. Earlier maximum covers the 3,776 training histories. No output from the twelve evaluation stations supplied a target.",
        "",
        "| Layout | Rule | Used | Fit | Identical | Parameters | Bytes | Earlier maximum |",
        "|---|---|---:|---:|---|---:|---:|---:|",
        *estimates,
        "",
    ]
    if paired:
        detail = parent.isolated(station.selectors)
        detail.trial = SimpleNamespace(
            stage=lambda: test, t=t, TEACHER=ready.check.TEACHER
        )
        lines.extend(
            [
                "Changes on the twelve evaluation stations. Gained and Lost compare with the unmodified Joint file. Missed and Extra compare with the supervised gated product on the same layout.",
                "",
                "| File | Rule | Measure | Total | Gained | Lost | Missed | Extra |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *paired,
                "",
                *detail.generated(),
            ]
        )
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


def report():
    collected = [v for source in training.SOURCES for v in report_source(source)]
    if not collected:
        return []
    return [
        START
        + " [Use the change in the question](ACTIVATIONS.md#can-we-infer-the-two-signs-from-paired-teacher-replies) and keep only pairs with opposite valid donor decisions. Neither correctness nor the reported measurement is used as a filter. A consistent donor can be wrong. The verifier still scores every independent evaluation reply against the actual evidence.",
        "",
        *supervision(),
        *collected,
    ]
