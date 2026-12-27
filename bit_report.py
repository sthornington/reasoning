"""Aggregate-only report of the fixed-storage precision study."""

import bit_deploy as d
import ffn_order_report
import reasoning_guard as guard
import trace_deploy as trace
from followups import row, wins
from reasoning_guard_report import TITLES
from skills_probe import digest
from width_study import read


def mapping():
    if not d.m.MARKER.is_file():
        return []
    record = d.m.verified(read(d.m.MARKER))
    scores = record["scores"]
    table = []
    for k in ("aligned", *d.m.EDITS):
        deltas = []
        for split in ("discovery", "replication"):
            base = scores["aligned"][split]
            target = scores[k][split]
            deltas.extend(
                [f"{target[field] - base[field]:+.4f}" for field in ("margin", "logp")]
            )
            deltas.extend([target["hits"], target["complete"]])
        sites = record["selected"].get(k, [])
        table.append(row(d.ARMS[k], ", ".join(map(str, sites)) or "–", *deltas))
    effects = record["effects"]
    return [
        "### Which projections should get four bits?",
        "",
        "The 120B teacher solved every development route. Each group of three questions changes one starting letter. We measure the correct first token’s logit minus the average for the other two correct letters. This cancels a fixed preference for any letter. Log P measures probability against the full vocabulary. Right counts first-token wins against the full vocabulary. Complete counts triples where every start is correct.",
        "",
        f"Replacing one projection at a time improved this margin at {sum(x > 0 for x in effects)} of 26 sites on the discovery set. The four largest signed effects determined the mapped edit. Weak selects the smallest absolute shifts. All three selections were frozen before comparing the joint effects on 20 separate families. Layer numbers start at zero. Deltas are against aligned Q2.",
        "",
        "| Placement | Layers | Margin Δ | Log P Δ | Right /36 | Complete /12 | Repeat margin Δ | Log P Δ | Right /180 | Complete /60 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "These tests decode the stored weights into BF16 and use the native model for computation. Replacing layer outputs and replacing the weights gave identical aggregate measurements. We verified both rollbacks. The deployed runtime uses its own arithmetic. First-token predictions alone cannot establish task success.",
        "",
    ]


def direct():
    measured = []
    changes = []
    sorted_changes = []
    aligned = None
    baseline = None
    for arm, title in d.ARMS.items():
        key = d.key(arm)
        if not d.tool.done(key).exists():
            continue
        done = read(d.tool.done(key))
        cfg = d.config(arm)
        tested = d.trial.replay_data(key, cfg, d.b.SOURCE, d.fmt(arm))
        if done["spec"] != cfg or done["digest"] != digest(tested):
            raise ValueError("Unverified deployment report")
        research, routes, guarded = tested
        _, pairs, _ = guard.validate(guarded, cfg["model"], "direct")
        metrics = [
            d.trial.count_routes(routes),
            wins(research["Compact-example"]["supplied"]["rows"]),
            wins(research[d.tool.STANDARD]["independent"]["rows"]),
            wins(research["Compact-example"]["independent"]["rows"]),
            {k for k, v in pairs.items() if v},
        ]
        elapsed = done["seconds"]
        measured.append(
            row(
                title,
                f"{cfg['weights']['bytes']:,}",
                f"{sum(done['buffers'].values()):,.0f}",
                f"{elapsed:.1f}" if elapsed else "–",
                *map(len, metrics),
            )
        )
        if arm == "wide":
            baseline = metrics
        elif baseline is not None:
            changes.append(row(title, *trace.transfer_counts(baseline, metrics)))
        if arm == "aligned":
            aligned = metrics
        elif arm.startswith("order-") and aligned is not None:
            sorted_changes.append(row(title, *trace.transfer_counts(aligned, metrics)))
    if not measured:
        return []
    out = [
        "### How much survives deployment?",
        "",
        "The same 3.43B checkpoint supplies every file. Each answer has 24 tokens. Research uses a frozen set of sources and tools. Reading supplies the sources with the shorter instructions and an example. Original and Compact count independent research under two sets of instructions. GPU MiB sums the model, compute and cache buffers for the tool server. Seconds cover the 288 routing calls in batches, excluding model startup. A dash marks missing timing.",
        "",
        "| File | Bytes | GPU MiB | Seconds | Routes /288 | Reading /24 | Original /24 | Compact /24 | Pairs /112 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *measured,
        "",
    ]
    if changes:
        out += [
            "The next table follows individual successes of the 3.43B Q4 reference. Kept and Lost partition those successes. New counts answers the reference missed.",
            "",
            "| File | Routes kept | Lost | New | Reading kept | Lost | New | Original kept | Lost | New | Compact kept | Lost | New | Pairs kept | Lost | New |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *changes,
            "",
        ]
    if sorted_changes:
        out += [
            "At the same file size, which successes did each ordering keep from aligned Q2? The two random controls show what changes when individual units move or whole blocks move together.",
            "",
            "| Ordering | Routes kept | Lost | New | Reading kept | Lost | New | Original kept | Lost | New | Compact kept | Lost | New | Pairs kept | Lost | New |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *sorted_changes,
            "",
        ]
    return out


def long_scores():
    mode = "deliberating"

    def verified(data, fp):
        _, pairs, groups = guard.validate(data, fp, mode)
        return (
            {k for k, hit in pairs.items() if hit},
            {k: {i for i in ids if pairs[i]} for k, ids in groups.items()},
            wins(data["games"]),
        )

    teacher, skills, games = verified(
        read(guard.ROOT / "teacher/deliberating.json"), guard.expected_id("teacher")
    )
    entries = [(d.ARMS[k], d.b.SOURCE, d.fmt(k)) for k in d.ARMS]
    entries.insert(1, ("1.96B Q4 mixed", trace.MODELS["mixed_3072"], d.FMT))
    table = []
    misses = []
    for title, name, fmt in entries:
        if not (
            d.pr.destination(name, fmt, False) / (mode + "-complete.json")
        ).exists():
            continue
        data, info = d.pr.checked(name, fmt, mode)
        weights = info["spec"]["weights"]
        pairs, by_kind, won = verified(data, weights["sha256"])
        times = info["measurements"]
        table.append(
            row(
                title,
                f"{weights['parameters'] / 1e9:.2f}",
                f"{weights['bytes']:,}",
                f"{sum(info['buffers'].values()):,.0f}",
                f"{sum(t[2] for t in times):.1f}" if times else "–",
                len(pairs),
                len(teacher & pairs),
                len(teacher - pairs),
                len(won),
                len(games - won),
            )
        )
        misses.append(row(title, *[len(skills[k] - by_kind[k]) for k in skills]))
    return [
        "### Reasoning under the same 768-token cap",
        "",
        f"These are ordinary generations from standalone files on the original panel. The 120B teacher solved {len(teacher)} pairs and {len(games)} games. Seconds sum generation calls for reasoning and interactive play. They exclude separate readout tests, loading and startup. Buffer totals use the reasoning server. The 1.96B file starts from a different trained checkpoint and provides a storage comparison.",
        "",
        "| File | Parameters B | Bytes | GPU MiB | Seconds | Pairs /112 | Teacher kept | Missed | Games /24 | Missed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "Each cell counts pairs the teacher solved and the file missed. Smaller counts are better.",
        "",
        row("File", *[TITLES[k] for k in skills]),
        "|---|" + "---:|" * len(skills),
        *misses,
        "",
    ]


def report():
    if not d.e.DONE.is_file():
        return []
    data = read(d.e.DONE)
    calib = d.b.checked()
    for k in d.e.ARMS:
        if (
            any(data[k][f] != v for f, v in d.e.config(k).items())
            or data[k]["bytes"] != d.e.path(k).stat().st_size
        ):
            raise ValueError("Unmatched model")
    low = data["aligned"]["bytes"]
    if (
        data["shuffled"]["bytes"] != low
        or d.b.BUDGET != d.pr.export_info(trace.MODELS["mixed_3072"], d.FMT)["bytes"]
    ):
        raise ValueError("Invalid storage comparison")
    return [
        "## Can full width do better at the same file size?",
        "",
        f"The [full-width test](ACTIVATIONS.md#can-a-full-width-model-retain-more-intelligence-at-the-same-file-size) keeps all 3.43B parameters under the {d.b.BUDGET:,}-byte limit set by the narrower Q4 file. Calibration recorded {calib['positions']:,} training positions across 182 projections. Aligned and shuffled importance vectors each give a {low:,}-byte file. Both use Q2_K for the projections and Q4_K for the tied embedding. Four Q4_K feed-forward outputs add {4 * d.patch.UPGRADE:,} bytes. Only completed tests appear below.",
        "",
        *mapping(),
        *ffn_order_report.report(),
        *ffn_order_report.response(),
        *direct(),
        *long_scores(),
    ]
