"""Aggregate checks of shared, reconstructed and shuffled teacher adapters."""

from math import sqrt
from statistics import mean

import channel_policy as cp
import gate_trial as g
import restore_web_report as r
from followups import row

NAMES = {
    "teacher": "120B teacher",
    "guard-strong": "Older cut with donor adapter",
    cp.BASE: "Recipient",
    **cp.FILES,
}
DB = {"neither", "wrong", "measurement"}
WEB = {"card", "mismatch"}


def scores(v):
    def count(metric, conditions):
        return sum(p[1] in conditions for p in v[metric])

    return [
        count("first", DB),
        count("first", WEB),
        count("minimal", DB),
        count("minimal", WEB),
        len(v["minimal"]),
        len(v["reading"]),
    ]


def retention(teacher, base, now):
    prior = base & teacher
    kept = now & teacher
    return [
        len(teacher),
        len(kept),
        len(teacher - kept),
        len(kept - prior),
        len(prior - kept),
        len(base - now),
    ]


def database_calls(score):
    return [
        sum(p[1] == condition for p in score[metric])
        for metric in ("first", "minimal")
        for condition in ("neither", "wrong", "measurement")
    ]


def deployed():
    rows = []
    calls = []
    for mode, budget in g.t.MODE.items():
        if not all(g.marker(k, mode).exists() for k in ("teacher", cp.BASE)):
            continue
        trials = {k: g.checked(k, mode) for k in NAMES if g.marker(k, mode).exists()}
        for k, (score, cost) in trials.items():
            calls.append(row(budget, NAMES[k], *database_calls(score)))
            kept = retention(
                *(trials[key][0]["minimal"] for key in ("teacher", cp.BASE, k))
            )
            rows.append(
                row(
                    budget,
                    NAMES[k],
                    *scores(score),
                    *kept,
                    f"{sum(cost['buffers'].values()):,.1f}" if cost else "–",
                    f"{cost['seconds']:.1f}" if cost else "–",
                )
            )
    return rows, calls


def reasoning():
    rows = []
    for panel, bench in {"premise": r.e, **r.rr.ua.PANELS}.items():
        if not bench.marker(cp.BASE).exists():
            continue
        teacher = r.rr.get(bench, panel, "teacher")
        trials = {
            k: r.rr.get(bench, panel, k)
            for k in (cp.BASE, *cp.FILES)
            if bench.marker(k).exists()
        }
        groups, hits = r.rr.matched(teacher, trials)
        for k, v in trials.items():
            games = (
                "–"
                if panel == "premise"
                else f"{len(v['wins'] & teacher['wins'])}/{len(teacher['wins'])}"
            )
            rows.append(
                row(
                    panel.capitalize(),
                    NAMES[k],
                    len(teacher["pairs"]),
                    *r.rr.comparison(groups, hits[cp.BASE], hits[k]),
                    games,
                )
            )
    return rows


def report():
    if not cp.DONE.exists():
        return []
    cfg, data = cp.verified()
    a, b = data["discover"], data["repeat"]
    controls = []
    for group, sites in zip(("Selected", "Quiet"), cp.w.select(a), strict=True):
        for i in sites:
            repeat = b["layers"][str(i)]
            controls.append(
                row(
                    group,
                    i,
                    *r.effects(a["base"], a["layers"][str(i)]["all"]),
                    *r.effects(b["base"], repeat["all"]),
                    *r.effects(b["base"], repeat["last"]),
                )
            )
    shared = sum(item["shared"] for item in data["stats"])
    total = cfg["width"] * len(data["stats"])
    energy = sum(item["energy"] for item in data["stats"])
    arms = []
    recipient = {
        "test": b["base"],
        "losses": cp.w.checked(cp.BASE)["losses"],
        "layers": [],
        "adapter_parameters": 0,
        "bytes": 0,
    }
    for k, v in {cp.BASE: recipient, **data["files"]}.items():
        err = (
            sqrt(sum(item[k] for item in data["stats"]) / energy)
            if k in cp.ALL
            else None
        )
        arms.append(
            row(
                NAMES[k],
                len(v["layers"]),
                f"{v['adapter_parameters']:,}",
                f"{v['bytes']:,}",
                f"{err:.4f}" if err is not None else "–",
                f"{mean(v['test']['margin'][::2]):+.3f}",
                f"{mean(v['test']['margin'][1::2]):+.3f}",
                *r.frequency(v["test"]),
                f"{cp.x.error(data, v['losses']):.5f}",
            )
        )
    results, calls = deployed()
    return [
        "### Can a tool adapter work after changing which channels survive?",
        "",
        f"The [transfer test](ACTIVATIONS.md#can-the-individually-selected-channels-inherit-a-working-database-policy) starts with an earlier 2.69B model trained on verified 120B tool actions. Its rank-eight adapter overlaps the new channel selection at {shared:,} of {total:,} positions ({shared / total:.1%}). The new recipient has four fitted projections, {cfg['parameters']:,} parameters and {cfg['bytes']:,} bytes. Each adapter adds the parameters and bytes below.",
        "",
        f"Shared copies the columns available in both files. Reconstruction estimates the missing part of the adapter's rank-eight response from {cfg['positions']:,} intact training positions. The shuffle preserves every fitted input weight within a layer and changes which channels it acts on. All output factors stay fixed. Relative error compares the rank-eight response on separate intact reasoning inputs to the original adapter across all 26 layers. Premise error compares the final response of the edited network to the intact parent on 32 reasoning pairs.",
        "",
        "A start means the probe favored the first token of a database command. Margins compare that token with the strongest alternative, averaged over the 24 requests in each condition. Missing and supplied count starts without and with the required card. Selective counts pairs with a start only when the card was missing. The exported adapter must reproduce the activation intervention after reload.",
        "",
        "| Adapter | Layers | Added parameters | Added bytes | Relative error | Missing margin | Supplied margin | Missing /24 | Supplied /24 | Selective /24 | Premise error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *arms,
        "",
        "We tested one layer at a time. Score subtracts any positive margin change with the card supplied from the change with the card missing. The training catalog determined one selected and one quiet layer in each depth range. Repeat uses a different catalog. Last applies the same update at the final prompt position alone.",
        "",
        "| Group | Layer | Missing | Supplied | Score | Repeat missing | Repeat supplied | Repeat score | Last missing | Last supplied | Last score |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *controls,
        "",
        "The independent catalog requires 72 database starts and 48 web starts. First counts correct commands including their arguments. Done requires the shortest valid sequence and a grounded answer. Kept and missed refer to teacher searches. Gains and losses compare teacher successes with the recipient. All lost includes every lost recipient search. Runtime covers the whole batch including reading.",
        "",
        "| Tokens | File | First database | First web | Done database | Done web | Done /120 | Reading /24 | Teacher | Kept | Missed | Gained | Lost | All lost | Buffers MiB | Seconds |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        "Each of these searches needs the exhibit card from the database. The measurement is absent, from another month or from the requested month. Each condition has 24 questions. The absent condition uses the same prompts as the missing card side of the activation test. First requires the right exhibit. Done also requires the remaining calls and answer to be correct.",
        "",
        "| Tokens | File | First, absent | First, wrong month | First, right month | Done, absent | Done, wrong month | Done, right month |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
        *calls,
        "",
        "Each reasoning match requires both variations of the same problem. Gains and losses refer to the same teacher successes. Intervals resample pairs within skills. All comparisons use development questions.",
        "",
        "| Panel | File | Teacher | Recipient kept | File kept | Both | Gained | Lost | Net | 95% interval | Teacher games kept |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *reasoning(),
        "",
    ]
