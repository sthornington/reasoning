"""Quantify surviving discrimination, fixed-cutoff limits and actual inherited files."""

from itertools import pairwise
from statistics import fmean
from types import SimpleNamespace

import dense_action_report as actions
import dense_clutter_report as contexts
import dense_inherit_trial as run
import dense_pair_sweep as sweep
import dense_request_report as requests
import dense_response_report as response
from followups import row

fit, t = run.fit, run.t
START = "**Could a single shift in YES preference recover the comparisons?**"


def separability(observations):
    """Orient each matched pair by the correct verdict. Exclude exact score ties."""
    if not observations or len(observations) % 8:
        raise ValueError("Unpaired threshold histories")
    z = [r[2] for r in observations]
    pairs = [
        (low, high) if i % 2 else (high, low)
        for o in range(0, len(z), 8)
        for i, (low, high) in enumerate(
            zip(z[o : o + 4], z[o + 4 : o + 8], strict=True)
        )
    ]
    # Sweep all open intervals between distinct margins. At a tie both
    # boundaries are excluded, so it can never improve the maximum.
    edges = sorted(set(z))
    maximum = max(
        (
            sum(x >= right and y <= left for x, y in pairs)
            for left, right in pairwise(edges)
        ),
        default=0,
    )
    return (
        len(pairs),
        fmean(z),
        fmean(x - y for x, y in pairs),
        sum(x > y for x, y in pairs),
        sum(x > 0 > y for x, y in pairs),
        maximum,
    )


def diagnostic():
    records, masks = [], {}
    for panel in (sweep.FIT, *sweep.CHECKS):
        if not sweep.marker(panel).is_file():
            continue
        observations = sweep.checked(panel)["observations"]
        indices = [(0, "wide", "uncut")]
        if panel == sweep.FIT:
            indices.append((1, fit.cap.GUIDED, sweep.BASE))
        else:
            for i, key in enumerate(fit.FILES):
                for j, method in enumerate(sweep.RULES):
                    indices.append((1 + len(sweep.RULES) * i + j, key, method))
        for j, name, rule in indices:
            obs = observations[j]
            count, mean, gap, *scores = separability(obs)
            records.append(
                row(panel, name, rule, count, f"{mean:.3f}", f"{gap:.3f}", *scores)
            )
            if rule in (sweep.BASE, "uncut"):
                masks[panel, name] = [v[0] for v in obs]
    if not records:
        return [], {}
    return [
        START
        + " For each pair subtract the NO score from the YES score on each question. Gap is the mean change in this margin between the question requiring YES and the one requiring NO. Ordered counts positive changes, even if the same reply would win twice. Zero counts pairs straddling zero in the right direction. Best uses a single cutoff chosen with the answers for each row. It is a retrospective ceiling for a constant shift under a strict binary comparison. It ignores other tokens, citations and invalid replies.",
        "",
        "| Panel | Mask | Rule | Pairs | Mean margin | Gap | Ordered | Zero | Best |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *records,
        "",
    ], masks


def openings(rows, examples, winners):
    texts = [
        text.strip().split(maxsplit=1)[0] if text.strip() else ""
        for (text, _, _), q in zip(rows, examples, strict=True)
        if q["form"] == fit.cap.cases.CARD
    ]
    label = {sweep.YES: "YES", sweep.NO: "NO"}
    return [
        len(texts),
        sum(v in label for v in winners),
        sum(v in label.values() for v in texts),
        sum(label.get(v) == word for v, word in zip(winners, texts, strict=True)),
    ]


def paired(panel, masks):
    parcel = panel == sweep.CHECKS[1]
    test = run.paired(parcel)
    if not any(
        test.marker(name).is_file()
        for name, (_, arm) in test.ARMS.items()
        if arm != run.check.JOINT
    ):
        return []
    donor = run.parcels.stage() if parcel else run.reference.donor()
    wide = run.reference.NAME
    teacher = run.check.TEACHER
    if not donor.marker(wide).exists():
        return []
    sources = {
        wide: donor,
        **{name: test for name in test.ARMS if test.marker(name).exists()},
    }
    measured = {
        name: study.experiment().checked(name) for name, study in sources.items()
    }
    gold = (
        test.experiment().checked(teacher)[2] if test.marker(teacher).is_file() else {}
    )
    summary, check, costs, comparison = [], [], [], []
    for name, (cfg, data, results) in measured.items():
        k, arm = sources[name].ARMS[name]
        for form in fit.cap.cases.FORMS:
            current = results[t.FIRST][form]
            base = measured[f"{k}-{run.check.JOINT}"][2][t.FIRST][form]
            old, now, target = map(
                response.pair_hits, (base, current, measured[wide][2][t.FIRST][form])
            )
            _, _, solved, valid, changes, *_ = contexts.differences(current)
            if solved != len(now):
                raise ValueError("Inconsistent pair count")
            summary.append(
                row(
                    name,
                    form,
                    len(current["solved"]),
                    len(current["cited"]),
                    len(now),
                    len(now & target),
                    len(target - now),
                    len(now - old),
                    len(old - now),
                    valid,
                    changes,
                )
            )
            for budget, ref in gold.items():
                tasks = ref[form]["solved"]
                pairs = response.pair_hits(ref[form])
                comparison.append(
                    row(
                        name,
                        form,
                        budget,
                        len(tasks),
                        len(tasks - current["solved"]),
                        len(pairs),
                        len(pairs - now),
                    )
                )
        if (name == wide or arm == fit.ALL) and (panel, k) in masks:
            trial = data["trials"][t.FIRST]
            check.append(
                row(name, *openings(trial["rows"], test.cases.cases(), masks[panel, k]))
            )
        for order, d in data["trials"].items():
            costs.append(
                row(
                    name,
                    order,
                    cfg["parameters"],
                    cfg["bytes"],
                    f"{sum(data['buffers'].values()):.2f}",
                    d["tokens"],
                    f"{d['seconds']:.2f}",
                )
            )
    lines = [
        f"**Physical adapter comparison on {panel}.** Require the correct verdict and both citations on each side of a relevant measurement change. Kept and Missed refer to successes of Wide Joint. Gained and Lost compare with Joint on that file. Valid counts unrelated changes with two valid replies. Flips counts verdict changes among them.",
        "",
        "| File | Context | Right /96 | Cited /96 | Pairs /48 | Kept | Missed | Gained | Lost | Valid /48 | Flips |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *summary,
        "",
        "| File | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]
    if check:
        lines.extend(
            [
                "On questions with extra cards, compare the mask's winning verdict token with the first word of the generated answer. Only YES and NO count as agreements.",
                "",
                "| File | Questions | Mask verdict | File verdict | Same verdict |",
                "|---|---:|---:|---:|---:|",
                *check,
                "",
            ]
        )
    if comparison:
        lines.extend(
            [
                "| File | Context | 120B budget | Teacher correct | Missed | Teacher pairs | Missed pairs |",
                "|---|---|---:|---:|---:|---:|---:|",
                *comparison,
                "",
            ]
        )
    return lines


def report():
    out, masks = diagnostic()
    tests, costs = [], []
    for k in fit.FILES:
        if not fit.marker(k).is_file():
            continue
        doc = fit.checked(k)
        info = doc["edits"][fit.ALL]
        costs.append(row(k, info["parameters"], info["bytes"], len(doc["changed"])))
        study = run.stage(k)
        for panel in t.PANELS:
            tests.extend(
                v.replace(
                    "after the tool correction", "after inheriting answer weights"
                )
                for v in requests.runs(panel, study)
            )
        broad = fit.cap.parent.isolated(actions)
        broad.request = SimpleNamespace(f=study.f, trial=study)
        tests.extend(
            v.replace(
                "after correcting tool choices", "after inheriting answer weights"
            )
            for v in broad.unrelated(study.stages()[1], True)
        )
    if costs:
        out.extend(
            [
                "**Does the wider student's answer training survive the cut?** [Cross the two sets of weights](ACTIVATIONS.md#is-the-lost-decision-in-the-inherited-weights-or-the-answer-training) at the same cost. Joint learned all fifteen components on the compact model. Verdict inherits only the two YES and NO components. Citation inherits the remaining thirteen. Inherited takes all fifteen from Wide. Revert restores Joint. Count the components that differ after matching the surviving channels. The remaining tensors in the two adapters agree exactly.",
                "",
                "| File | Parameters | Bytes | Different components /15 |",
                "|---|---:|---:|---:|",
                *costs,
                "",
                *tests,
                *(v for panel in sweep.CHECKS for v in paired(panel, masks)),
            ]
        )
    return out
