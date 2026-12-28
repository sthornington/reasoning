"""Report first-token causal effects separately from generated behavior and costs."""

import math
import random
from itertools import pairwise
from statistics import mean

import evidence_scales as e
import month_progress as mp
import preserve_report as pr
from followups import row
from width_study import read


def forecast(v):
    change = v["forecast"]
    return [
        mean(change[3:48:4]) - mean(change[:48:4]),
        math.sqrt(mean(x * x for x in change[48:])),
    ]


def contrast(first, second):
    """One resampling unit per exhibit, keeping the two inequalities together."""
    for panel in (first, second):
        e.summary(panel)
    delta = [a[0] - b[0] for a, b in zip(first, second, strict=True)]
    effect = [
        (delta[j] - delta[j + 1] + delta[j + 2] - delta[j + 3]) / 2
        for j in range(0, 48, 4)
    ]
    rng = random.Random(316783)
    samples = sorted(math.fsum(rng.choices(effect, k=12)) / 12 for _ in range(2000))
    return sum(x > 0 for x in effect), mean(effect), samples[49], samples[1949]


def differences(guide, data):
    conditional, reverse, common = e.keys(guide)
    for i, panel in enumerate(("Catalog", "New names")):
        selected = data[conditional]["panels"][i]
        for label, control in (
            ("Unedited", data[e.r.source(guide)]["panels"][i]["own"]),
            ("Lower both", data[common]["panels"][i]["own"]),
            ("Reversed", data[reverse]["panels"][i]["own"]),
            ("Transferred", selected["other"]),
        ):
            n, change, lo, hi = contrast(selected["own"], control)
            yield row(
                guide, panel, label, n, f"{change:+.3f}", f"{lo:+.3f} to {hi:+.3f}"
            )


def shared(a, b, x, y, teacher):
    """Compare the same cases within each guide before intersecting outcomes."""
    gained, lost = (x - a) & (y - b), (a - x) & (b - y)
    return [
        len(v)
        for v in (
            a & b,
            x & y,
            a & b & x & y,
            gained,
            lost,
            gained & teacher,
            lost & teacher,
        )
    ]


def repeats(files):
    import gate_trial as g

    comparisons = (
        ("Conditional", "", 0),
        ("Reverse", "", 1),
        ("Lower both", "", 2),
        ("Conditional plus increase", "-up", 0),
        ("Common increase", "-up", 1),
        ("Other guide’s scales", "-borrow", 0),
    )
    bases = [e.r.source(guide) for guide in e.ARMS]
    rows = []
    for mode, limit in g.t.MODE.items():
        ready = {k for k in files if g.marker(k, mode).exists()}
        if not ready.issuperset(["teacher", *bases]):
            continue
        answers = {k: g.checked(k, mode)[0] for k in ready}
        for name, suffix, i in comparisons:
            keys = [e.keys(guide + suffix)[i] for guide in e.ARMS]
            if not ready.issuperset(keys):
                continue
            for task, field in (("Search", "minimal"), ("Reading", "reading")):
                scores = [answers[k][field] for k in [*bases, *keys, "teacher"]]
                rows.append(row(limit, name, task, *shared(*scores)))
    if not rows:
        return []
    return [
        "The next table matches individual successes across guides. Before and after count cases solved by both files at that stage. Kept requires both files to stay correct. A repeated gain or loss requires the same change on the same case in both files. The final two columns restrict those changes to problems solved by the 120B teacher at the same budget.",
        "",
        "| Tokens | Change | Task | Before | After | Kept | Gained twice | Lost twice | Teacher gains | Teacher losses |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def decisions(rows):
    """Match every conflict score to the sufficient-evidence score on that question."""
    e.summary(rows)
    return [(a[0], b[0]) for a, b in zip(rows[::2], rows[1::2], strict=True)]


def hits(pairs, threshold):
    return sum(b <= threshold < a for a, b in pairs)


def best(pairs):
    # Every nonempty interval between adjacent observed scores has fixed accuracy.
    values = sorted({v for pair in pairs for v in pair})
    choices = [0.0] + [(a + b) / 2 for a, b in pairwise(values)]
    return max(choices, key=lambda x: (hits(pairs, x), -abs(x), -x))


def threshold_test(catalog, renamed, labels):
    if len(set(labels)) != 12 or len(labels) != 12:
        raise ValueError("Incorrect exhibit identities")
    original, new = map(decisions, (catalog, renamed))
    order = sorted(labels)
    held = 0
    for j, label in enumerate(labels):
        i = order.index(label)
        training = original[: 2 * i] + original[2 * i + 2 :]
        held += hits(new[2 * j : 2 * j + 2], best(training))
    return [
        sum(a > b for a, b in new),
        hits(new, 0),
        hits(new, best(original)),
        held,
        hits(new, best(new)),
    ]


def report():
    internal, accuracy, estimates, behavior, costs = [], [], [], [], []
    thresholds = []
    files = ["teacher"]
    compared = []
    for guide in e.ARMS:
        if not e.marker(guide).exists():
            continue
        doc = read(e.marker(guide))
        data = e.verify(guide, doc)
        base = e.r.source(guide)
        compared.extend(differences(guide, data))
        arms = [base, *e.keys(guide)]
        raised = guide + "-up"
        if e.marker(raised).exists():
            extra = e.verify(raised, read(e.marker(raised)))
            if data[base] != extra[base]:
                raise ValueError("Starting activation probes changed on replay")
            arms.extend(e.keys(raised))
            data.update(extra)
            combined, common = e.keys(raised)
            for i, panel in enumerate(("Catalog", "New names")):
                own = data[combined]["panels"][i]["own"]
                for control in (base, e.keys(guide)[0], common):
                    n, change, lo, hi = contrast(own, data[control]["panels"][i]["own"])
                    compared.append(
                        row(
                            guide + " plus increase",
                            panel,
                            e.t.FILES[control],
                            n,
                            f"{change:+.3f}",
                            f"{lo:+.3f} to {hi:+.3f}",
                        )
                    )
        borrowed = guide + "-borrow"
        if e.marker(borrowed).exists():
            extra = e.verify(borrowed, read(e.marker(borrowed)))
            key = e.keys(borrowed)[0]
            arms.append(key)
            data[key] = extra[key]
            for i, panel in enumerate(("Catalog", "New names")):
                measured = data[key]["panels"][i]
                for label, reference in (
                    ("Unedited", data[base]["panels"][i]["own"]),
                    ("Own fit", data[e.keys(guide)[0]]["panels"][i]["own"]),
                    ("Transferred", measured["other"]),
                ):
                    n, change, lo, hi = contrast(measured["own"], reference)
                    compared.append(
                        row(
                            guide + " using " + e.donor(borrowed) + " scales",
                            panel,
                            label,
                            n,
                            f"{change:+.3f}",
                            f"{lo:+.3f} to {hi:+.3f}",
                        )
                    )
        files.extend(arms)
        for key in arms:
            entry = data[key]
            label = e.t.FILES[key]
            thresholds.append(
                row(
                    label,
                    *threshold_test(
                        *(v["own"] for v in entry["panels"]), e.w.g.book.TOPICS
                    ),
                )
            )
            if key != base:
                estimates.append(
                    row(
                        label,
                        f"{doc['config']['parameters']:,}",
                        f"{doc['config']['bytes']:,}",
                        f"{entry['changed']:,}",
                        f"{entry['rms']:.5f}" if entry["rms"] is not None else "–",
                        *(
                            [f"{a:+.4f}" for a in forecast(entry)]
                            if entry["forecast"] is not None
                            else ["–", "–"]
                        ),
                    )
                )
            for i, rec in enumerate(entry["panels"]):
                wrong, readable, gap, web, excess, pairs = e.summary(rec["own"])
                prior = e.summary(data[base]["panels"][i]["own"])[2]
                transfer = e.summary(rec["other"])[2] if key != base else None
                internal.append(
                    row(
                        label,
                        ("Catalog", "New names")[i],
                        f"{wrong:+.3f}",
                        f"{readable:+.3f}",
                        f"{gap:+.3f}",
                        f"{gap - prior:+.3f}",
                        f"{transfer - prior:+.3f}" if transfer is not None else "–",
                        web,
                        excess,
                        pairs,
                    )
                )
            for i, sample in enumerate(entry["physical"]):
                loss, sets = e.p.metrics(sample)
                losses = e.p.losses(data[base]["physical"][i], sample)
                accuracy.append(
                    row(
                        label,
                        ("Fit", "Check")[i],
                        f"{loss:.4f}",
                        *(
                            x
                            for u, v in zip(sets, losses, strict=True)
                            for x in (len(u), v)
                        ),
                    )
                )
        a, b = mp.comparisons(base, arms)
        behavior += a
        costs += b
    if not internal:
        return []
    lines = [
        "### Can a final projection distinguish conflicting evidence from sufficient evidence?",
        "",
        "These [edits](ACTIVATIONS.md#can-a-final-projection-distinguish-conflicting-evidence-from-sufficient-evidence) only change the final down projection’s existing scales in each full-command file. The first table describes the fit. RMS measures the fractional adjustment before rounding. Predicted gap is the linearized change in web preference for conflicting versus sufficient evidence. Protected drift is the predicted RMS change in the original top-two margin at command endings and reasoning openings.",
        "",
        "| File | Parameters | Bytes | Scales changed | RMS | Predicted gap | Protected drift |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *estimates,
        "",
        "The following table uses reloaded files. Gap is the average web log odds with a conflicting observation minus the same quantity with the correct observation. Change compares with the corresponding full-command source. Transferred repeats that change calculation after moving the edit’s activation difference to the opposite observation. Pairs counts a web opening on the conflicting side only. A non-web opening can still be wrong. Both panels reuse source measurements.",
        "",
        "| File | Panel | Conflict | Sufficient | Gap | Change | Transferred | Web on conflict /24 | Web on sufficient /24 | Pairs /24 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *internal,
        "",
        "A [follow-up](ACTIVATIONS.md#can-a-common-increase-recover-the-missing-searches) adds a positive common shift to the original targets. Rows marked plus increase compare that conditional edit with controls. A gain on the gap need not increase correct openings or completed decisions.",
        "",
        "Rows using the [other guide’s scales](ACTIVATIONS.md#does-the-same-physical-edit-work-after-changing-the-guide) copy the fitted projection byte for byte into the receiving file. These rows have no new fit or forecast. Own fit uses the recipient’s original conditional edit. Transferred refers only to the activation exchange between observations within a single model.",
        "",
        "The following comparisons subtract each control’s gap from the conditional edit’s gap. Positive values favor the conditional edit. The exploratory intervals resample 12 exhibits 2,000 times, keeping both inequalities and both observations together. They describe variation across exhibits on this snapshot.",
        "",
        "| Guide | Panel | Control | Positive /12 | Gap difference | Descriptive 95% interval |",
        "|---|---|---|---:|---:|---|",
        *compared,
        "",
        "Could one decision threshold recover the distinction on the new names? This retrospective diagnostic calls the web when its log odds exceed a threshold. Each pair requires a call only with conflicting evidence. Ordered counts cases where such a threshold exists for that individual pair. Zero uses the fixed threshold zero. Catalog chooses one threshold on all original exhibits. Held out fits on the original catalog after excluding the target exhibit, then tests both inequalities under its new name. Best fixed selects one threshold on the test scores themselves. It bounds any single threshold. Held out uses twelve separate fits and can exceed this number. Zero and the model’s first token can differ because the diagnostic pools tokens into groups.",
        "",
        "Fit maximizes correct pairs over midpoints of adjacent scores and zero. Ties favor smaller absolute thresholds, then the lower threshold. The panels share measurements. These calculations do not change weights or run any tools.",
        "",
        "| File | Ordered /24 | Zero | Catalog | Held out | Best fixed |",
        "|---|---:|---:|---:|---:|---:|",
        *thresholds,
        "",
        "At each supplied prefix, require all expected tokens including termination. Lost counts original successes on the same questions. Preferences require the correct first differing token to outrank the paired alternative on both sides.",
        "",
        "| File | Panel | Tool loss | Exact /32 | Lost | Pairs /16 | Lost | Preferences /16 | Lost | Commands /48 | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *accuracy,
        "",
    ]
    if behavior:
        lines += [
            "The independent catalog lets each file choose actions and follow up on tool results. Done requires the correct answer and minimal tool sequence. Reading provides the two records directly.",
            "",
            "| Tokens | File | Web | Database | Answer | Invalid | Cutoff | Right | Done | Pairs /60 | Reading /24 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *pr.actions(files),
            "",
            "Gains and losses compare the same 120B successes against each corresponding full-command source. All lost includes regressions on tasks that the teacher missed.",
            "",
            "| Panel | File | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *behavior,
            "",
            "| Panel | File | Runtime buffers MiB | Total batch seconds |",
            "|---|---|---:|---:|",
            *costs,
            "",
        ]
    return lines + repeats(files)
