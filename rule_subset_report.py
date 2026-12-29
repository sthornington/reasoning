"""Aggregate responses to evidence reversals and two-layer interventions."""

from statistics import mean

import rule_fresh as fresh
import rule_subset as s
from followups import row
from width_study import read

r, n = s.r, s.n


def decisions(qs, data):
    """Distinguish a repeated choice from a cutoff or an unrecognized answer."""
    rows = data["rows"]
    states = [state for _, call in data["calls"] for _, state in call]
    pairs = {}
    for q, record, state in zip(qs, rows, states[: len(rows)], strict=True):
        if record["uid"] != q.uid:
            raise ValueError("Crossed reply")
        if q.domain != "evidence":
            continue
        pred = record["pred"].strip().upper() if record["done"] else ""
        key = q.uid.rsplit("-", 1)[0]
        pairs.setdefault(key, []).append((q.answer, pred, state))
    result = {}
    for key, pair in pairs.items():
        if len(pair) != 2 or {v[0] for v in pair} != {"A", "B"}:
            raise ValueError("Incomplete correction")
        a, b = [v[1] for v in pair]
        if any(v not in ("A", "B") for v in (a, b)):
            state = "invalid"
        elif a == b:
            state = "constant"
        elif a == pair[0][0]:
            state = "right"
        else:
            state = "reversed"
        result[key] = (state, all(v[2] == "limit" for v in pair))
    return result


def outcomes():
    names = {
        "teacher": "120B teacher",
        r.BASE: "2.69B recipient",
        n.PARENT: "Calculation",
        n.FULL: "Rank eight",
        n.HALF: "Rank four",
        **r.rm.SUBSET,
    }
    if not all(fresh.marker(k).exists() for k in names if k not in r.rm.SUBSET):
        return []
    results = {}
    qs = fresh.fresh.panel()[0]
    for k in names:
        if not fresh.marker(k).exists():
            continue
        summary = fresh.checked(k)
        values = decisions(qs, read(fresh.marker(k)))
        solved = {i for i, (status, _) in values.items() if status == "right"}
        if len(values) != 8 or solved != summary["groups"]["evidence"]:
            raise ValueError("Mismatched paired scores")
        results[k] = values
    shared = {
        i
        for i in results[r.BASE]
        if all(results[k][i][0] == "right" for k in ("teacher", r.BASE))
        and all(results[k][i][0] != "right" for k in (n.HALF, n.FULL))
    }
    lines = [
        "### Did changing the measurement change the final answer?",
        "",
        "Each of eight Fresh pairs reverses the required A or B choice by replacing one reading. Constant means the same valid choice twice. Reversed means that both answers were incorrect and different. Invalid includes a cutoff or any unrecognized reply. Shared losses are the pairs solved by both teacher and recipient and lost by both projected ranks. The last column counts constant answers on those losses where both prompts reached the work limit before the reserved final answer.",
        "",
        "| File | Right | Constant | Reversed | Invalid | Shared losses | Recovered | Constant on losses | Both at work limit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in results.items():
        lines.append(
            row(
                names[k],
                *(
                    sum(status == x for status, _ in v.values())
                    for x in ("right", "constant", "reversed", "invalid")
                ),
                len(shared),
                sum(v[i][0] == "right" for i in shared),
                sum(v[i][0] == "constant" for i in shared),
                sum(v[i] == ("constant", True) for i in shared),
            )
        )
    return [*lines, ""]


def shared(ref, recipient, trial):
    old = set(ref) & set(recipient)
    new = set(ref) & set(trial)
    return [
        len(ref),
        len(old),
        len(new),
        len(old & new),
        len(new - old),
        len(old - new),
    ]


def correction_counts(values, scored, prior):
    """Audit the free answers against scored pairs before examining losses."""
    solved = {key for key, (status, _) in values.items() if status == "right"}
    if solved != set(scored) or not prior <= values.keys():
        raise ValueError("Mismatched correction pairs")
    lost = prior - solved
    repeated = [values[key] for key in lost if values[key][0] == "constant"]
    return [
        len(values),
        len(solved),
        len(prior & solved),
        len(solved - prior),
        len(lost),
        len(repeated),
        sum(limit for _, limit in repeated),
    ]


def game_results():
    import rule_retention as retention
    from parcel_report import separators, stages

    rows, overlap, corrections = [], [], []
    for panel, bench in {"fresh": fresh, **retention.rec.ua.PANELS}.items():
        if not bench.marker(s.CONTROL).exists():
            continue
        if panel == "main":
            layouts = r.live.layouts()
        elif panel == "fresh":
            layouts = fresh.fresh.panel()[1]
        else:
            layouts = bench.panel()[1]
        cases = {}
        for k in ("teacher", r.BASE, s.PARENT, s.KEEP, s.CONTROL):
            if not bench.marker(k).exists():
                continue
            summary = retention.rec.get(bench, panel, k)
            cases[k] = summary
            data = read(bench.marker(k))
            games = data["games"]
            total, _, two, _, _, won = stages(games, layouts)
            if won != len(summary["wins"]):
                raise ValueError("Game totals changed")
            detail = separators(games, layouts)
            if detail is None and k != "teacher":
                raise ValueError("Missing student replies")
            order, extra = detail[3:5] if detail else ("–", "–")
            label = "120B teacher" if k == "teacher" else retention.NAMES[k]
            rows.append(row(panel.capitalize(), label, total, two, won, order, extra))
            if k not in ("teacher", r.BASE) and {"teacher", r.BASE} <= cases.keys():
                if panel != "fresh":
                    qs = r.live.fresh() if panel == "main" else bench.panel()[0]
                    prior = cases[r.BASE]["groups"]["evidence"]
                    scores = summary["groups"]["evidence"]
                    if not (prior | scores) <= cases["teacher"]["groups"]["evidence"]:
                        raise ValueError("Unverified teacher correction")
                    counts = correction_counts(decisions(qs, data), scores, prior)
                    corrections.append(row(panel.capitalize(), label, *counts))
                for task, field in (
                    ("Game wins", "wins"),
                    ("Reasoning pairs", "pairs"),
                ):
                    overlap.append(
                        row(
                            panel.capitalize(),
                            label,
                            task,
                            *shared(
                                cases["teacher"][field],
                                cases[r.BASE][field],
                                summary[field],
                            ),
                        )
                    )
    if not rows:
        return []
    lines = [
        "### Did the layer choice help infer the button order?",
        "",
        "Strict wins require two distinct tests and the right three letters together. The diagnostic allows only additional spaces and commas. Extra counts correct orders that failed the format requirement. A dash means the original teacher run did not store final replies. We [scheduled two other panels](ACTIVATIONS.md#does-the-game-difference-replicate-on-other-buttons) after seeing Fresh.",
        "",
        "| Panel | File | Games | Both tests | Strict wins | Correct order allowing separators | Extra |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Use the same teacher successes in each comparison. Shared counts decisions kept by both the recipient and the edit. Gains and losses count the teacher successes kept by just one. Reasoning pairs require two correct answers and exclude interactive games.",
        "",
        "| Panel | File | Task | Teacher | Recipient kept | Edit kept | Shared | Gain | Loss |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *overlap,
        "",
    ]
    if corrections:
        lines += [
            "### Which corrections did the layer choices lose?",
            "",
            "Each pair changes one reading and requires the opposite choice. The teacher solved every pair counted as a success here. Shared, gained and lost compare the edit with the same unadapted student. Repeated counts losses where the edit made the same valid choice twice. The last column counts those repeats where both prompts reached the deliberation limit before the final answer. This breakdown followed inspection of the Main scores.",
            "",
            "| Panel | File | Pairs | Solved | Shared | Gained | Lost | Repeated on losses | Both at limit |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *corrections,
            "",
        ]
    return lines


def report():
    lines = outcomes() + game_results()
    if not s.DONE.exists():
        return lines
    data = s.checked()
    labels = {s.tag(v["layers"]): r.rm.SUBSET[k] for k, v in data["files"].items()}
    lines += [
        "### Which layer updates preserved the response to corrections?",
        "",
        "We [tested all sixteen subsets](ACTIVATIONS.md#which-of-four-layer-updates-change-the-response-to-a-corrected-reading) of the rank-four adapter. Smaller errors mean a closer match to the unadapted response for evidence and the four-layer response for rules. Scores average the two errors. The two exports use the lowest and highest score among two-layer candidates on discovery alone. Direct pairs require both A versus B margins to be positive under a forced choice without deliberation. Those margins played no role in the selection.",
        "",
        "| Panel | Layers | Export | Evidence error | Rule error | Score | Direct pairs | Pairs tested | Mean margin |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split, (_, count) in s.SPLITS.items():
        for subset in s.SUBSETS:
            k = s.tag(subset)
            metrics = data[split][k]
            margins = metrics["margin"]
            pairs = sum(
                min(a, b) > 0 for a, b in zip(margins[::2], margins[1::2], strict=True)
            )
            lines.append(
                row(
                    split.capitalize(),
                    k,
                    labels.get(k, "–"),
                    *(f"{x:.4f}" for x in metrics["errors"]),
                    f"{mean(metrics['errors']):.4f}",
                    pairs,
                    count,
                    f"{mean(margins):+.3f}",
                )
            )
    lines += [
        "",
        "The base stays at 2.69B. These exports retain two of the four original updates with unchanged rank and scaling. Both passed exact hidden state replay and rollback checks on both panels.",
        "",
        "| Export | Parameters added | Bytes added |",
        "|---|---:|---:|",
    ]
    for k in (s.PARENT, s.KEEP, s.CONTROL):
        v = s.f.checked(k)
        lines.append(row(r.ALL[k], f"{v['adapter_parameters']:,}", f"{v['bytes']:,}"))
    return [*lines, ""]
