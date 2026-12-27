"""Aggregate within-family causal comparisons and deployment outcomes."""

from statistics import mean, median

import interchange as t
import interchange_export as edge
import interchange_fit as fit
from condition_report import interval
from depth_fit import FINAL, sample_name
from followups import row, wins
from precision_trial import count_routes
from reasoning_guard import validate
from relay_study import check, path
from route_restore_report import mcp
from width_study import SEEDS, read

KINDS = {"total": "Sum", "record": "Correction", "rule": "Entry", "gap": "Difference"}


def sets(answers):
    valid, hit = t.hits(answers)
    groups = t.groups("test")
    n = len(groups) // 2
    if [g["letters"] for g in groups] != ["AB"] * n + ["XY"] * n:
        raise ValueError("Unmatched answer labels")
    solved = {i for i in range(n) if all(hit[4 * i : 4 * i + 4])}
    change = {i for i in range(n) if all(hit[4 * i : 4 * i + 2])}
    stable = {i for i in range(n) if all(hit[4 * i + 2 : 4 * i + 4])}
    other = {i for i in range(n) if all(hit[4 * (n + i) : 4 * (n + i) + 4])}
    if solved != change & stable or n != 128:
        raise RuntimeError("Malformed test split")
    return {
        "valid": sum(valid),
        "score": sum(hit),
        "flip": len(change),
        "same": len(stable),
        "AB": solved,
        "XY": other,
        "both": solved & other,
    }


def compare(before, after):
    effects = [100 * (int(i in after) - int(i in before)) for i in range(128)]
    return (
        len(before & after),
        len(before - after),
        len(after - before),
        f"{mean(effects):+.2f}",
        interval(effects),
    )


def shifts(data, site):
    return [
        a - b
        for x, y in zip(data[str(site)], data["base"], strict=True)
        for a, b in zip(x, y, strict=True)
    ]


def mapping(data):
    rows = []
    for role in ("small", "student", "middle", "dense"):
        if role not in data:
            continue
        info = data[role]
        site = info["best"]

        def measure(key, info=info, site=site):
            v = info[key]
            return [
                mean(x)
                for x in zip(
                    *t.score(t.groups(key), v["base"], v[str(site)]), strict=True
                )
            ]

        observed = measure("repeat")
        repeated = t.score(
            t.groups("repeat"), info["repeat"]["base"], info["repeat"][str(site)]
        )
        rows.append(
            row(
                t.ROLES[role],
                site,
                f"{measure('map')[2]:+.3f}",
                *[f"{x:+.3f}" for x in observed],
                interval([x[2] for x in repeated]),
            )
        )
    if not rows:
        return []
    return [
        "### Which attention outputs respond to a change that matters?",
        "",
        "At one layer at a time, swap attention outputs between questions differing by one digit. Repeat the identical digit change in a context where it should leave the answer unchanged. Use the same sign for both changes. The score subtracts the second effect from the first in logit units. Pick the largest score of eight sites on 18 groups, separately for each model. The other columns use 36 independent groups, with a 95% interval from 2,000 resamples of whole groups. Different models can have different logit scales.",
        "",
        "| Model | Layer | Selection | Reversal | Stable | Difference | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---|",
        *rows,
        "",
    ]


def behavior(data, edits, ports):
    values = {}
    for role in ("teacher", "dense", "middle", "student", "small"):
        if role in data:
            values[role] = (
                "120B direct" if role == "teacher" else t.ROLES[role],
                data[role],
            )
    values.update({a: (fit.ARMS[a], rec) for a, rec in edits.items()})
    values.update(
        {"q4-" + a: ("Q4 · " + edge.ARMS[a], rec) for a, rec in ports.items()}
    )
    if not values:
        return []
    scores = {k: sets(v["answers"]) for k, (_, v) in values.items()}
    counts = []
    details = []
    contrasts = []
    for k, (title, _) in values.items():
        v = scores[k]
        both = v["both"]

        def missed(role, both=both, k=k):
            return (
                len(scores[role]["both"] - both)
                if role in scores and role != k
                else "–"
            )

        counts.append(
            row(
                title,
                *[v[z] for z in ("valid", "score", "flip", "same")],
                len(v["AB"]),
                len(v["XY"]),
                len(both),
                missed("dense"),
                missed("teacher"),
            )
        )
        details.append(
            row(
                title,
                *[sum(t.groups("test")[i]["kind"] == z for i in both) for z in KINDS],
            )
        )
    for prefix in ("", "q4-"):
        for ref in ("base", "ordinary", "offset", "hard"):
            key = prefix + "paired"
            reference = "small" if not prefix and ref == "base" else prefix + ref
            if key in scores and reference in scores:
                contrasts.append(
                    row(
                        values[key][0],
                        values[reference][0],
                        *compare(scores[reference]["both"], scores[key]["both"]),
                    )
                )
    for prefix in ("", "q4-"):
        for x, y in (
            ("masspair", "mass"),
            ("masspair", "massshift"),
            ("masspair", "paired"),
            ("mass", "ordinary"),
        ):
            a, b = prefix + x, prefix + y
            if a in scores and b in scores:
                contrasts.append(
                    row(
                        values[a][0],
                        values[b][0],
                        *compare(scores[b]["both"], scores[a]["both"]),
                    )
                )
    for arm in ports:
        native = arm if arm != "base" else "small"
        if native in scores:
            key = "q4-" + arm
            contrasts.append(
                row(
                    values[key][0],
                    values[native][0],
                    *compare(scores[native]["both"], scores[key]["both"]),
                )
            )
    out = [
        "### Does the student learn when a change should alter the decision?",
        "",
        "A group contains two questions where a digit changes the correct choice and two where it leaves the choice unchanged. Repeat each group with different answer letters. All models get eight tokens for a free answer. Valid and Right count replies across both alphabets. Reversal and Stable require both answers in the indicated pair with A and B. AB and XY require four correct. Both requires all eight. Missed counts groups the named reference solved on both alphabets and this model lost. The 120B reference uses direct mode. The 14B model supplies training scores.",
        "",
        "| Model | Valid /1024 | Right /1024 | Reversal /128 | Stable /128 | AB /128 | XY /128 | Both /128 | Missed 14B | Missed 120B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *counts,
        "",
        "Groups correct on both alphabets out of 32 per task. Difference is a new question type. The other three change wording from training.",
        "",
        "| Model | Sum | Correction | Entry | Difference |",
        "|---|---:|---:|---:|---:|",
        *details,
        "",
    ]
    if contrasts:
        out += [
            "The first model gains and loses complete groups relative to the second. Percentage points and 95% intervals use 2,000 resamples of the 128 groups. Both alphabets stay together. This is a single training seed with exploratory comparisons.",
            "",
            "| Model | Reference | Shared | Lost | Gained | Net pp | 95% interval |",
            "|---|---|---:|---:|---:|---:|---|",
            *contrasts,
            "",
        ]
    return out


def training(data, edits, routes):
    if not edits:
        return []
    ref = data["dense"]
    target = shifts(ref["repeat"], ref["best"])
    site = data["small"]["best"]
    baseline = t.spec("small")["source"]
    old = count_routes(
        check(
            read(path(sample_name(SEEDS[0], "base", "plain"), FINAL, "direct")),
            baseline,
            FINAL,
            "direct",
        )
    )
    rows = [
        row(
            "Predict no change",
            f"{mean(map(abs, target)):.3f}",
            "0.000",
            "–",
            "–",
            "–",
            "–",
        )
    ]
    for a, record in {"small": data["small"], **edits}.items():
        v = record["repeat"]
        changes = shifts(v, site)
        err = mean(abs(x - y) for x, y in zip(target, changes, strict=True))
        score = mean(
            x[-1] for x in t.score(t.groups("repeat"), v["base"], v[str(site)])
        )
        if a == "small":
            title, model, fp, now = "Starting 2.45B", t.SOURCE, baseline, old
        else:
            title, model, fp, now = (
                fit.ARMS[a],
                fit.name(a),
                record["model"],
                count_routes(routes[a]),
            )
        tools = mcp(model, fp)
        rows.append(
            row(
                title,
                f"{err:.3f}",
                f"{score:+.3f}",
                len(now),
                len(old - now),
                len(now - old),
                len(tools) if tools is not None else "–",
            )
        )
    return [
        "### Does the transferred effect help on other tasks?",
        "",
        "Across 144 replication prompts compare the change in the A versus B margin under each model’s own swap with the 14B donor’s change. Error is mean absolute distance in logits. Contrast subtracts the stable effect from the reversal effect. Each reloaded model then answers routes without any swap and uses the original independent tool instructions. Lost and Gained compare routes with the starting student.",
        "",
        "| Model | Error | Contrast | Routes /288 | Lost | Gained | Tools /24 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def deployment(ports):
    rows = []
    for arm, result in ports.items():
        research, routes, guard = edge.verify(arm, result)
        info = result["spec"]
        _, pairs, _ = validate(guard, info["model"], "direct")
        original = research[edge.tool.STANDARD]
        compact = research["Compact-example"]
        rows.append(
            row(
                edge.ARMS[arm],
                f"{info['weights']['bytes']:,}",
                f"{sum(result['buffers'].values()):,.0f}",
                f"{1000 * median(result['timings'][:-1]):.1f}",
                len(count_routes(routes)),
                sum(pairs.values()),
                sum(g["correct"] for g in guard["games"]),
                len(wins(original["independent"]["rows"])),
                len(wins(compact["independent"]["rows"])),
                len(wins(compact["supplied"]["rows"])),
            )
        )
    if not rows:
        return []
    return [
        "### Does the transfer survive a standalone Q4 export?",
        "",
        "Each file has 2,447,539,200 parameters. GPU MiB sums reported model, cache and compute buffers during the choice test. Batch ms gives median elapsed time per full batch of 24 choice prompts, including the local request and excluding tokenization, answer decoding, startup and retrieval. Separate direct runs measure routes, unrelated reasoning pairs and interactive games. Tool decisions compare the original instructions and a shorter version, each with an answer example. Reading uses the shorter version with records supplied.",
        "",
        "| Q4 model | File bytes | GPU MiB | Batch ms | Routes /288 | Pairs /112 | Games /24 | Tools /24 | Short /24 | Reading /24 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def results():
    data = {
        role: t.checked(role)
        for role in (*t.ROLES, "teacher")
        if t.output(role).exists()
    }
    if not data:
        return []
    if any(
        len({v[k] for a, v in data.items() if a != "teacher"}) > 1
        for k in ("tokens", "evaluation")
    ):
        raise ValueError("Different vocabularies or tokenization")
    edits = {a: read(fit.record(a)) for a in fit.ARMS if fit.record(a).exists()}
    routes = {a: fit.verify(a, x) for a, x in edits.items()}
    ports = {a: read(edge.done(a)) for a in edge.ARMS if edge.done(a).exists()}
    return [
        "## Can a larger model teach the effect of a changed premise?",
        "",
        "Compare [the preselected interventions](ACTIVATIONS.md#can-a-larger-model-teach-the-effect-of-changing-a-premise) on models of different widths. Train six attention matrices in a 2.45B student on 576 questions. Compare the 14B model’s top choice with its two-option probabilities. The swap experiment also fits the change caused by exchanging attention outputs. A control assigns another group’s change within the same domain. The saved student runs alone. Each experiment starts before the earlier route fit. After the ordinary fit produced mostly invalid replies, we added three experiments marked plus options. These also reward assigning first-token probability to either allowed training letter. No constraint is imposed on generation.",
        "",
        *mapping(data),
        *behavior(data, edits, ports),
        *training(data, edits, routes),
        *deployment(ports),
    ]
