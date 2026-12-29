"""Aggregate evidence selection diagnostics, standalone trials and controls."""

from statistics import mean

import card_order_report
import gate_direction
import gate_factorial
import gate_trial as trial
import gate_width
import state_gate as h
import state_protect as p
import work_switch
from followups import row


def report():
    import action_bridge
    import action_filter
    import action_recovery
    import action_refit
    import argument_progress
    import argument_switch
    import capacity_report
    import card_parity
    import channel_policy_report
    import command_margin_report
    import command_replay
    import command_starts
    import continue_report
    import contract_trial
    import cutoff_report
    import deletion_report
    import evidence_live
    import evidence_scale_report
    import evidence_triples
    import exchange_answers
    import gate_boundary
    import gate_exchange
    import gate_guidance
    import gate_phase
    import gate_prefix
    import month_depth
    import month_progress
    import month_stages
    import month_trace
    import native_actions
    import order_replay
    import packed_gain
    import paired_stream
    import parcel_report
    import preserve_report
    import projection_exchange_report
    import reasoned_action
    import reconstruction_report
    import refit_deliberation
    import refit_report
    import refit_transfer_report
    import refit_work
    import request_stop
    import restore_web_report
    import rule_choice_report
    import rule_factor_report
    import rule_invariant_report
    import rule_names_report
    import rule_product_report
    import rule_protect_report
    import rule_report
    import rule_retention
    import rule_structure_report
    import rule_trace_report
    import selection_audit
    import selection_matched
    import stream_balance
    import stream_geometry
    import stream_modes
    import stream_pairing
    import stream_reason
    import stream_stop
    import stream_transfer
    import trade_actions
    import trade_overlap
    import trade_report
    import trajectory_cut
    import trajectory_prompt
    import transfer_exchange_report
    import web_exchange_report
    import web_reverse_report
    import width_answers
    import width_transfer
    import work_cross
    import writer_angle
    import writer_cross
    import writer_delta
    import writer_distill
    import writer_effect
    import writer_error
    import writer_geometry
    import writer_host
    import writer_identity
    import writer_mask
    import writer_recovery
    import writer_reference
    import writer_sign
    import writer_sites
    import writer_tools
    import writer_unaided

    if not h.DONE.exists():
        return []
    data = h.checked()
    lines = [
        "## Can the student distinguish a matching card from a distractor?",
        "",
        "For the 2.69B student with the layer 0 change we [crossed the requested name with one of the supplied cards](ACTIVATIONS.md#does-the-first-lookup-depend-on-the-requested-exhibit). A second card is always irrelevant. Without any measurement the student should choose the web if it has the right card, or request the card if it is missing. Every group includes both exhibits and both cards. With no cards at all, the student should always request the catalog. Counts use the highest scoring token across the vocabulary. The margin averages the signed log odds for the correct tool versus the other tool.",
        "",
        "| Panel | Catalog without cards /12 | Catalog with decoys /12 | Web with matching card /12 | Complete groups /6 | Margin |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, rec in data["panels"].items():
        val = rec["base"]
        lines.append(
            row(
                label,
                rec["empty"]["fact"],
                val["fact"],
                val["web"],
                val["groups"],
                f"{mean(val['margins']):+.3f}",
            )
        )
    lines.extend(
        [
            "",
            "### Which activations carry the evidence distinction?",
            "",
            "We exchange the final input of a down projection between prompts about the same exhibit with different supplied cards. Higher drop means the intervention weakened the distinction. We selected sites individually on the original panel and tested four at a time. Positive counts the groups with a drop. Fresh first and fresh last use the same twelve new names and assignments with opposite card orders. The random and quiet controls share some sites. Negative drops are possible.",
            "",
            "| Sites | Layers | Panel | Drop | Positive /6 |",
            "|---|---|---|---:|---:|",
        ]
    )
    for key, ids in data["sites"].items():
        for label, rec in data["panels"].items():
            changes = h.delta(rec["base"], rec[key])
            lines.append(
                row(
                    key,
                    ", ".join(map(str, ids)),
                    label,
                    f"{mean(changes):+.3f}",
                    sum(v > 0 for v in changes),
                )
            )
    lines.append("")
    complete = {k: p.checked(k) for k in p.FILES if p.marker(k).exists()}
    if complete:
        lines.extend(
            [
                "## Can we change the first decision without disturbing earlier decisions?",
                "",
                "Each [rank-eight refit](ACTIVATIONS.md#can-we-protect-earlier-decisions-while-changing-the-first-lookup) updates four input factors after adding unrelated exhibit cards to verified 120B examples. The open fit omits the projection step. The others constrain the change to be orthogonal to 256 sampled inputs per layer. Drift is the relative change in the adapter output on those fixed inputs after export, measured in RMS amplitude and averaged over the four layers. The inputs themselves can change when earlier layers are edited. File size is the adapter alone.",
                "",
                "| Refit | Updated parameters | Adapter bytes | Minimum guard rank | Fixed input drift |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for k, d in complete.items():
            lines.append(
                row(
                    p.FILES[k],
                    f"{h.COUNT * p.s.d.RANK * p.s.n.b.WIDTH:,}",
                    f"{d['edits'][k]['bytes']:,}",
                    min(d["ranks"]),
                    f"{100 * mean(d['drift']):.4f}%",
                )
            )
        lines.extend(
            [
                "",
                "All results below require only the first token. Correct arguments, citations and conclusions are required in the autonomous comparisons. The original catalog overlaps training. The two fresh rows share examples.",
                "",
                "| File | Panel | Catalog /12 | Web /12 | Groups /6 | Margin |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for k, d in complete.items():
            for label, v in d["panels"].items():
                lines.append(
                    row(
                        p.FILES[k],
                        label,
                        v["fact"],
                        v["web"],
                        v["groups"],
                        f"{mean(v['margins']):+.3f}",
                    )
                )
        lines.append("")
    lines += gate_width.report()
    lines += gate_factorial.report()
    lines += gate_direction.report()
    lines += work_switch.report()
    lines += trial.t.route.axis.report()
    for mode, limit in trial.t.MODE.items():
        lines += independent(mode, limit)
        lines += order_replay.first_report(mode)
        if mode == "direct":
            lines += order_replay.report()
    return (
        lines
        + gate_guidance.report()
        + gate_guidance.failure_report()
        + gate_boundary.report()
        + gate_prefix.report()
        + gate_phase.report()
        + gate_exchange.report()
        + paired_stream.report()
        + stream_geometry.report()
        + stream_balance.report()
        + stream_transfer.report()
        + width_transfer.report()
        + width_answers.report()
        + stream_modes.report()
        + stream_pairing.report()
        + stream_reason.report()
        + stream_stop.report()
        + work_cross.report()
        + trajectory_cut.report()
        + trade_report.report()
        + trade_overlap.report()
        + trade_actions.report()
        + native_actions.report()
        + evidence_triples.report()
        + card_parity.report()
        + month_trace.report()
        + month_progress.report()
        + month_depth.report()
        + month_stages.report()
        + argument_progress.report()
        + argument_switch.report()
        + request_stop.report()
        + preserve_report.report()
        + web_exchange_report.report()
        + web_reverse_report.report()
        + evidence_scale_report.report()
        + command_margin_report.report()
        + cutoff_report.report()
        + evidence_live.report()
        + refit_report.report()
        + projection_exchange_report.report()
        + exchange_answers.report()
        + transfer_exchange_report.report()
        + selection_audit.report()
        + selection_matched.report()
        + deletion_report.report()
        + reconstruction_report.report()
        + restore_web_report.report()
        + command_starts.report()
        + command_replay.report()
        + continue_report.report()
        + channel_policy_report.report()
        + rule_report.report()
        + rule_product_report.report()
        + rule_factor_report.report()
        + rule_structure_report.report()
        + rule_invariant_report.report()
        + rule_trace_report.report()
        + rule_retention.report()
        + rule_names_report.report()
        + rule_protect_report.report()
        + rule_choice_report.report()
        + capacity_report.report()
        + refit_transfer_report.report()
        + refit_deliberation.report()
        + refit_work.report()
        + packed_gain.report()
        + writer_distill.report()
        + writer_geometry.report()
        + writer_delta.report()
        + writer_effect.report()
        + writer_identity.report()
        + writer_error.report()
        + writer_angle.report()
        + writer_sign.report()
        + writer_sites.report()
        + writer_recovery.report()
        + writer_recovery.tools()
        + writer_tools.report()
        + writer_mask.report()
        + writer_host.report()
        + writer_unaided.report()
        + writer_cross.report()
        + writer_reference.report()
        + trajectory_prompt.report()
        + parcel_report.report()
        + action_bridge.report()
        + reasoned_action.report()
        + action_recovery.report()
        + action_filter.report()
        + action_refit.report()
        + contract_trial.report()
    )


def independent(mode, limit):
    records = {
        k: trial.checked(k, mode) for k in trial.FILES if trial.marker(k, mode).exists()
    }
    if not records:
        return []
    lines = [
        f"## Can the model choose between zero, one and two calls at {limit} tokens?",
        "",
        "The [independent catalog](ACTIVATIONS.md#does-the-lookup-repair-survive-an-independent-catalog) changes all twelve aliases, bindings, numbers and the question. The monthly USGS observations recur. Each trial supplies two cards and either no observation, a relevant one or a misleading one. First requires the right request and argument. Grounded requires the correct answer and sources. Complete also requires exactly the necessary calls in order. Both requires complete solutions in both comparison directions for one evidence state. Reading supplies the right card and observation. Whole requires all twelve questions for one exhibit, including reading.",
        "",
        "Losses use the same policy and the same 120 tool questions. A dash means an unfinished reference or unrecorded cost. GPU buffers include the adapter. Seconds sum batched model calls.",
        "",
        "| File | First /120 | Grounded /120 | Complete /120 | Both /60 | Reading /24 | Whole /12 | Teacher lost | Layer 0 parent lost | GPU MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, (r, cost) in records.items():
        lines.append(
            row(
                trial.FILES[k],
                *(
                    len(r[n])
                    for n in (
                        "first",
                        "correct",
                        "minimal",
                        "pairs",
                        "reading",
                        "whole",
                    )
                ),
                *(
                    len(records[b][0]["minimal"] - r["minimal"])
                    if b in records
                    else "–"
                    for b in ("teacher", h.PARENT)
                ),
                f"{sum(cost['buffers'].values()):,.2f}" if cost else "–",
                f"{cost['seconds']:.2f}" if cost else "–",
            )
        )
    lines.extend(
        [
            "",
            "Complete decisions by evidence supplied, out of 24 in each condition. Wrong and mismatched observations belong to another exhibit and reverse the correct verdict. Only the final column permits zero calls.",
            "",
            "| File | Neither | Wrong observation only | Right observation only | Right card only | Right card and wrong observation | Both right |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k, (r, _) in records.items():
        lines.append(
            row(
                trial.FILES[k],
                *(
                    sum(tag == q for _, tag, _ in r["minimal"] | r["reading"])
                    for q in trial.CONDITIONS
                ),
            )
        )
    scores = {
        k: (r["correct"], r["minimal"], r["reading"]) for k, (r, _) in records.items()
    }
    return [
        *lines,
        "",
        *retained(scores, limit),
        *group_report(records, limit),
        *matched(records, limit),
        *conditional_report(records, limit),
        *width_changes(records, limit),
        *card_order_report.paired(scores, f"independent catalog at {limit} tokens"),
        *(card_order_report.next_report(scores, mode) if mode == "direct" else []),
        *(card_order_report.mask_table(scores, mode) if mode == "direct" else []),
    ]


def conditional_groups(scores):
    """Keep both comparison directions distinct within each exhibit."""

    def keys(field, condition):
        return {(name, above) for name, tag, above in scores[field] if tag == condition}

    reading = keys("reading", "reading")
    card = keys("first", "measurement")
    month = keys("first", "mismatch")
    both = card & month
    complete = keys("minimal", "measurement") & keys("minimal", "mismatch") & reading
    if not complete <= both:
        raise ValueError("Complete trajectory lacked a correct first call")
    return (card & reading, month & reading, both, both & reading, complete)


def conditional_report(records, limit):
    order = trial.t.order
    if "teacher" not in records or not set(order.RECOVERY).intersection(records):
        return []
    teacher = conditional_groups(records["teacher"][0])[-1]
    rows = []
    for k in (
        "teacher",
        *order.PRIMARY,
        *order.ACTION,
        *order.REASONED,
        *order.RECOVERY,
        *order.FILTERED,
        *order.REFIT,
        *order.STREAM,
        *trial.t.native.STREAM,
        *order.BALANCE,
        *trial.t.native.BALANCE,
    ):
        if k not in records:
            continue
        groups = conditional_groups(records[k][0])
        rows.append(row(trial.FILES[k], *map(len, groups), len(teacher - groups[-1])))
    return [
        f"### Does the next action follow one changed record at {limit} tokens?",
        "",
        "Match three independent trials on the same exhibit and comparison direction. With all the evidence present the student must give the grounded verdict immediately. Replacing the right card requires a catalog request. Replacing the measurement requires a web request. Calls must use the right argument. Each column except the last counts groups out of 24. The first two require the correct first request plus the reading verdict. Both requests allows a reading error. All first requires both first requests and the reading verdict. All complete also requires both searches to finish with the supported answer and no extra calls. Teacher missed counts complete groups the teacher solved and the student lost.",
        "",
        "| File | Card and reading | Web and reading | Both requests | All first | All complete | Teacher missed |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def width_changes(records, limit):
    import action_filter
    import action_recovery
    import action_refit

    widths = ("intact", "cut")

    def measures(key):
        data = records[key][0]
        return [data[k] for k in ("first", "correct", "minimal", "reading")] + list(
            conditional_groups(data)[-2:]
        )

    parents = [action_recovery.a.source(w) for w in widths]
    if not all(k in records for k in parents):
        return []
    wide, cut = map(measures, parents)
    labels = ("First", "Grounded", "Complete", "Reading", "All first", "All complete")
    rows = []
    for fit, label in (
        (action_recovery, "Full command"),
        (action_filter, "Protect verdicts"),
        (action_refit, "Restore requests"),
    ):
        edits = [fit.arms(w)[0] for w in widths]
        if not all(k in records for k in edits):
            continue
        new_wide, new_cut = map(measures, edits)
        for metric, x, y, u, v in zip(
            labels, wide, new_wide, cut, new_cut, strict=True
        ):
            rows.append(
                row(
                    label,
                    metric,
                    len(y - x),
                    len(v - u),
                    len((y - x) & (v - u)),
                    len(x - y),
                    len(u - v),
                    len((x - y) & (u - v)),
                )
            )
    if not rows:
        return []
    return [
        f"### Did the same decisions change at both widths with {limit} tokens?",
        "",
        "Compare each edit against the original adapter at that width. Shared counts require the same test item and the same direction of change in both models. All first and All complete use the three versions above. Wide has 3.22B parameters and cut has 2.69B. The students have a common ancestor.",
        "",
        "| Fit | Decision | Wide gained | Cut gained | Shared gains | Wide lost | Cut lost | Shared losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def retained(scores, limit):
    if "teacher" not in scores:
        return []
    lines = [
        f"### Which independent teacher decisions survived at {limit} tokens?",
        "",
        "Each cell counts shared successes, teacher successes the student missed, then student successes the teacher missed. The 120 tool decisions and 24 reading questions use the same evidence and budget. Grounded allows extra calls. Strict requires the correct sequence.",
        "",
        "| Student | Grounded shared / lost / added | Strict shared / lost / added | Reading shared / lost / added |",
        "|---|---:|---:|---:|",
    ]
    for k, sets in scores.items():
        if k != "teacher":
            cells = [
                f"{len(gold & s)} / {len(gold - s)} / {len(s - gold)}"
                for gold, s in zip(scores["teacher"], sets, strict=True)
            ]
            lines.append(row(trial.FILES[k], *cells))
    return [*lines, ""]


def matched(records, limit):
    rows = []
    for draw, prefix in enumerate(("guard-", "repeat-"), 1):
        source = prefix + "strong"
        if source not in records:
            continue
        left = records[source][0]
        for name in ("near", "open", "random"):
            key = prefix + name
            if key not in records:
                continue
            right = records[key][0]
            cells = []
            for metric in ("minimal", "pairs", "reading"):
                a, b = left[metric], right[metric]
                cells.append(f"{len(a - b)} / {len(a & b)} / {len(b - a)}")
            rows.append(row(draw, trial.FILES[key], *cells))
    if not rows or not set(p.REPEAT).intersection(records):
        return []
    return [
        f"### Does the mapped edit beat its matched controls at {limit} tokens?",
        "",
        "Compare the protected mapped fit to controls using [the same draw of training data](ACTIVATIONS.md#do-the-strong-layers-beat-neighboring-layers-after-training). Each cell shows successes unique to the mapped fit, shared successes, then successes unique to the control. Both requires the two directions of a comparison. These draws reuse the same student, teacher actions and evaluation questions.",
        "",
        "| Draw | Control | Complete /120 | Both /60 | Reading /24 |",
        "|---:|---|---:|---:|---:|",
        *rows,
        "",
    ]


def group_report(records, limit):
    mapped = "guard-strong"
    if mapped not in records or len(records) < 2:
        return []
    lines = [
        f"### Which exhibit pairs improved at {limit} tokens?",
        "",
        "Group each exhibit with the partner that supplies its misleading observation. Compare the protected mapped refit with each other file. A win means more correct outcomes within one of the six groups. Both counts comparisons completed in both directions. Each cell shows wins, ties and losses. Two groups can share an irrelevant card, so these are descriptive counts.",
        "",
        "| Compared with | Complete | Both | Reading |",
        "|---|---:|---:|---:|",
    ]
    for k, (scores, _) in records.items():
        if k == mapped:
            continue
        cells = []
        for metric in ("minimal", "pairs", "reading"):
            changes = []
            for i in range(0, 12, 2):
                names = trial.book.TOPICS[i : i + 2]
                changes.append(
                    sum(v[0] in names for v in records[mapped][0][metric])
                    - sum(v[0] in names for v in scores[metric])
                )
            cells.append(
                f"{sum(x > 0 for x in changes)} / {changes.count(0)} / {sum(x < 0 for x in changes)}"
            )
        lines.append(row(trial.FILES[k], *cells))
    return [*lines, ""]
