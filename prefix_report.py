"""Aggregate matching and deployment reports for the conditional update."""

from statistics import mean

import live_reserve as live
import prefix_deploy as deploy
import prefix_effect as study
import prefix_fit as fit
from condition_report import interval
from followups import row, wins
from logic_report import compare_retention, live_scores
from reasoning_guard_report import TITLES
from skills_probe import digest
from width_study import read


def metrics(baseline, target):
    deltas = [100 * (a[0] - b[0]) for a, b in zip(baseline, target, strict=True)]
    return [
        *(f"{mean(x[j] for x in target):.5f}" for j in range(3)),
        f"{mean(deltas):+.2f}",
        sum(x > 0 for x in deltas),
        interval(deltas) if any(deltas) else "–",
    ]


def mapping(data):
    rows = []
    comparisons = []
    for split, label in (("map", "Discovery"), ("rep", "Repeat")):
        outcomes = data["results"][split]
        prior = outcomes["small"]
        for arm in ("small", *study.SETS):
            loc = data["sites"].get(arm, [])
            rows.append(
                row(
                    label,
                    arm,
                    ", ".join(map(str, loc)) or "–",
                    len(prior),
                    *metrics(prior, outcomes[arm]),
                )
            )
        if split == "rep":
            for arm in ("weak", "random"):
                comparisons.append(
                    row(
                        "Selected vs " + arm,
                        *metrics(outcomes[arm], outcomes["selected"])[3:],
                    )
                )
    return [
        "### Where does compression change the response to a premise?",
        "",
        "Both questions see the same partial work. The reference is the 3.22B model. Small is the unedited 1.96B model. Each substitution restores four larger feed-forward blocks. We [rank the blocks](ACTIVATIONS.md#can-the-smaller-model-respond-to-a-premise-while-it-works) on eight pairs and repeat the joint interventions on 16 others. These temporary restorations add parameters.",
        "",
        "Focus measures the error in the change of next-token probabilities at up to four positions most sensitive to the premise in the reference model. All measures that error across every sampled position. TV is the mean distance from the reference distribution on each question. Lower is better for all three. Gain is 100 times the reduction in focus error. Improved counts pairs with positive gain. Exploratory intervals resample complete pairs 2,000 times.",
        "",
        "| Panel | Intervention | Layers | Pairs | Focus | All | TV | Gain | Improved | 95% interval |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "How much does the selected restoration improve on the other placements on the repeat panel?",
        "",
        "| Comparison | Gain | Improved /16 | 95% interval |",
        "|---|---:|---:|---:|",
        *comparisons,
        "",
    ]


def direct(cfg, key, model):
    t = deploy.trace
    data = t.trial.replay_data(key, cfg, model, t.FMT)
    info = read(t.tool.done(key))
    if digest(data) != info["digest"] or info["spec"] != cfg:
        raise ValueError("Invalid tool run")
    tools, routes, guard = data
    _, pairs, _ = t.pr.validate(guard, cfg["model"], "direct")
    return {
        "Routes": t.trial.count_routes(routes),
        "Read": wins(tools["Compact-example"]["supplied"]["rows"]),
        "Search": wins(tools[t.tool.STANDARD]["independent"]["rows"]),
        "Search with example": wins(tools["Compact-example"]["independent"]["rows"]),
        "Short pairs": {k for k, v in pairs.items() if v},
    }


def deployments():
    t = deploy.trace
    guards = []
    details = []
    summaries = []
    initial = None
    for role, arm in live.PREFIX.items():
        if not t.tool.done(deploy.key(arm)).is_file():
            continue
        if initial is None:
            initial = direct(
                deploy.baseline(), t.tag(study.drift.BASE), study.drift.SOURCE
            )
        cfg = deploy.config(arm)
        results = direct(cfg, deploy.key(arm), fit.name(arm))
        for k, old in initial.items():
            current = results[k]
            guards.append(
                row(
                    arm,
                    k,
                    len(old),
                    len(current),
                    len(old & current),
                    len(old - current),
                    len(current - old),
                )
            )
        if not live.path(role, "reserve").is_file():
            continue
        original = live_scores("small", "reserve")[0]
        updated, data = live_scores(role, "reserve")
        teacher = live_scores("teacher", "ordinary")[0]
        comparison = compare_retention(original, updated, teacher)
        for k, v in comparison.items():
            details.append(row(arm, TITLES[k], *v))
        pairs = [
            sum(v[i] for k, v in comparison.items() if k != "game") for i in range(6)
        ]
        summaries.append(
            row(
                arm,
                f"{cfg['weights']['bytes']:,}",
                *pairs[:4],
                *comparison["game"][:4],
                f"{sum(a for a, _ in data['calls']):.1f}",
                f"{sum(data['buffers'].values()):,.0f}",
            )
        )
    if not guards:
        return []
    out = [
        "### What survives the conditional update after Q4 export?",
        "",
        "Each short test compares against the original 1.96B Q4 export. Read supplies both records. Search requires the model to choose the records independently.",
        "",
        "| Update | Test | Prior | After | Kept | Lost | New |",
        "|---|---|---:|---:|---:|---:|---:|",
        *guards,
        "",
    ]
    if summaries:
        out += [
            "Both exports use the live deadline on the 112 pairs and 24 games. Missed counts successes of the 120B teacher the edited file lost. Seconds cover generation calls. GPU memory sums model, compute and cache buffers.",
            "",
            "| Update | Bytes | Pairs kept | Lost | New | Missed | Games kept | Lost | New | Missed | Seconds | MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *summaries,
            "",
            "| Update | Skill | Kept | Lost | New | Missed | Teacher solved and lost | Teacher solved and gained |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *details,
            "",
        ]
    return out


def report():
    if not study.DONE.is_file():
        return []
    out = mapping(study.validate(read(study.DONE)))
    if not fit.DONE.is_file():
        return out
    rows = []
    baseline = None
    for arm in fit.ARMS:
        fit.verified(arm)
        meta = read(fit.folder(arm) / "study.json")
        prior = meta["before"]["scores"]
        if baseline is None:
            baseline = meta
            rows.append(row("Original", *metrics(prior, prior)))
        elif (
            meta["before"] != baseline["before"]
            or meta["targets"] != baseline["targets"]
        ):
            raise ValueError("Unmatched teaching examples")
        rows.append(row(arm, *metrics(prior, meta["after"]["scores"])))
    return out + [
        "### Did the fixed-size edit recover the response to a changed premise?",
        "",
        "The [four updates](ACTIVATIONS.md#can-a-fixed-size-update-recover-that-response) use the same 48 training pairs. Paired and ordinary use the selected sites. Weak and random use the paired objective at their respective sites. Results cover 16 other pairs after merging and reloading each BF16 file. These measurements use supplied partial work. Only the autonomous checks can establish whether generation improved.",
        "",
        "| Update | Focus | All | TV | Gain | Improved /16 | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *deployments(),
    ]
