"""Aggregate logic decisions, including invariant controls, across novel structures."""

from statistics import mean

import live_reserve as live
import logic_groups as g
import logic_map as m
import logic_teacher as teacher
from followups import row
from skills_probe import digest
from width_study import read

NAMES = {"parent": "3.22B", "small": "1.96B"}


def original():
    results = []
    for role in ("teacher", "core", "small"):
        for mode in live.MODES if role != "teacher" else ("ordinary",):
            file = live.path(role, mode)
            if not file.is_file():
                continue
            data = read(file)
            hits, _, _ = live.check(data, live.spec(role, mode))
            rows = [
                (q, r)
                for q, r in zip(live.fresh(), data["rows"], strict=True)
                if q.domain == "logic"
            ]
            if len(rows) != 32 or any(
                a.answer == b.answer
                for (a, _), (b, _) in zip(rows[::2], rows[1::2], strict=True)
            ):
                raise ValueError("Unmatched logic pairs")
            offered = [
                r["pred"]
                in q.prompt.removeprefix("One of ")
                .split(" holds a key.")[0]
                .split(", ")
                and r["done"]
                for q, r in rows
            ]
            valid = [
                (rows[i][1]["pred"], rows[i + 1][1]["pred"])
                for i in range(0, 32, 2)
                if all(offered[i : i + 2])
            ]
            correct = [hits[q.uid] for q, r in rows]
            results.append(
                row(
                    live.LABELS[role],
                    mode,
                    sum(r["done"] for _, r in rows),
                    sum(offered),
                    sum(correct),
                    len(valid),
                    sum(a != b for a, b in valid),
                    sum(
                        x and y
                        for x, y in zip(correct[::2], correct[1::2], strict=True)
                    ),
                )
            )
    return results


def aggregated(groups, split, sites):
    # Resampling a spelling is not a new independent structure.
    shifts = m.effects(groups, sites)
    by_structure = {k: [] for k in g.COUNTS}
    questions = g.panel(split)
    for j, v in enumerate(shifts):
        by_structure[questions[4 * j].need, questions[4 * j + 2].need].append(v)
    if any(len(items) != g.SPLITS[split] for items in by_structure.values()):
        raise ValueError("Unbalanced structures")
    per_type = [mean(items) for items in by_structure.values()]
    return [f"{mean(per_type):+.4f}", sum(x > 0 for x in per_type)]


def activation_results():
    if not m.MARKER.is_file():
        return []
    record = m.validate(read(m.MARKER))
    rows = []
    for role, panels in record["data"].items():
        for selection, sites in record["sites"].items():
            rowdata = []
            for kind in m.PARTS:
                for split in m.PANELS:
                    rowdata.extend(aggregated(panels[split][kind], split, sites))
            rows.append(
                row(NAMES[role], selection, ", ".join(map(str, sites)), *rowdata)
            )
    return [
        "### Which outputs respond to the relevant change?",
        "",
        "Each value measures the drop in the correct letter’s logit advantage when we swap layer outputs at the final prompt position. Subtract the same shift between the same letters under the stable condition. A positive value means the swap affected the relevant decision more. Positive counts structural groups out of six. We average single-site effects. A group of layers can behave differently if changed together.",
        "",
        "The 3.22B attention discovery column alone determines the selected layers for both sizes. Layer numbers start at zero. Feed-forward outputs at the same layers are a comparison. Each replication column uses different structures and different candidate letters. A measured effect on a score cannot establish that the model solves the whole puzzle.",
        "",
        "| Student | Selection | Layers | Attention | Positive | Repeat | Positive | Feed-forward | Positive | Repeat | Positive |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    prior = original()
    if not prior:
        return []
    output = [
        "## Why do logic decisions still fail?",
        "",
        "In each fresh pair one changed claim changes who holds a key. Offered counts answers naming one of the four choices exactly. Legal pairs require two such answers. Changed counts legal pairs where the names differed. A change can still leave one or both decisions wrong.",
        "",
        "| Model | Policy | Finished /32 | Offered /32 | Correct /32 | Legal pairs /16 | Changed | Both correct /16 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *prior,
        "",
        "The [controlled follow-up](ACTIVATIONS.md#does-a-changed-clue-matter-to-the-answer) changes one candidate in one statement. Depending on the required number of true claims, that same change should either reverse the decision or leave a third person as the answer. Each four-question group has both conditions. Each split has six independent structural groups with multiple versions of each. The alphabets are disjoint.",
        "",
        *activation_results(),
    ]
    if teacher.DONE.is_file():
        rows = []
        for split in teacher.SPLITS:
            responses = teacher.responses(split)
            if digest(responses) != read(teacher.DONE)[split]:
                raise ValueError("Changed teacher panel")
            panel = g.panel(split)
            results = teacher.metrics(panel, [r["answer"] for r in responses])
            rows.append(
                row(
                    split,
                    len(panel),
                    sum(r["finished"] for r in responses),
                    results["legal"],
                    results["right"],
                    len(panel) // 4,
                    results["flip"],
                    results["stable"],
                    len(results["both"]),
                )
            )
        output += [
            "### Does the 120B teacher solve the controls?",
            "",
            "Each generation has 768 tokens and sees one question. Flip and Stable require both answers under their condition. Complete requires all four answers.",
            "",
            "| Set | Questions | Finished | Legal | Correct | Groups | Flip | Stable | Complete |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
        ]
        import logic_fit

        if logic_fit.duplicate_control():
            output += [
                f"The teacher and answer key gave identical training labels on all {len(logic_fit.training('paired'))} complete legal groups. The paired update and its answer-key control therefore share one run. This comparison cannot establish a benefit from imitating the teacher.",
                "",
            ]
        extra = logic_fit.training("salvage")
        repeated = logic_fit.training("repeat")
        if len(extra) != len(repeated):
            raise ValueError("Unequal exposure controls")
        unique = [
            len({item[0] for group in groups for item in group})
            for groups in (extra, repeated)
        ]
        output.extend(
            [
                f"The additional training comparison uses {len(extra) * 4} teacher decisions per epoch. Salvage uses {unique[0]} distinct questions by taking both answers of each intact pair, including those from incomplete groups. Repeat uses {unique[1]} distinct questions by drawing extra groups from the complete set. The loss compares only the two questions of each original pair. The test set is unchanged.",
                "",
            ]
        )
        fits = []
        for role, model in NAMES.items():
            for arm in logic_fit.FITS:
                if not logic_fit.path(role, arm).is_file():
                    continue
                checked = logic_fit.verified(role, arm)
                groups = logic_fit.training(arm)
                fits.append(
                    row(
                        model,
                        arm,
                        len({q[0] for g in groups for q in g}),
                        4 * len(groups),
                        len(checked["history"]),
                        ", ".join(map(str, checked["spec"]["indices"])),
                    )
                )
        if fits:
            output.extend(
                [
                    "The following rank-eight updates passed the training and source rollback checks. Independent testing of the merged weights and actual exports is reported separately. A completed fit does not establish a reasoning gain.",
                    "",
                    "| Student | Fit | Unique questions | Decisions per epoch | Updates | Attention output layers |",
                    "|---|---|---:|---:|---:|---|",
                    *fits,
                    "",
                ]
            )
    return output + deployments() + position_report() + policy_report()


def decision_change(original, edited):
    from condition_report import interval

    qs = g.panel("test")
    by_structure = {k: [] for k in g.COUNTS}
    if not (original | edited) <= {q.uid for q in qs}:
        raise ValueError("Unknown decision")
    for i in range(0, len(qs), 4):
        scores = by_structure[qs[i].need, qs[i + 2].need]
        scores.extend(
            100 * (int(q.uid in edited) - int(q.uid in original))
            for q in qs[i : i + 4]
        )
    if any(len(v) != g.SPLITS["test"] * 4 for v in by_structure.values()):
        raise ValueError("Unbalanced decision changes")
    shifts = [mean(v) for v in by_structure.values()]
    return [
        len(original & edited),
        len(original - edited),
        len(edited - original),
        sum(x > 0 for x in shifts),
        f"{mean(shifts):+.2f}",
        interval(shifts),
    ]


def deployments():
    import logic_deploy as d
    from followups import wins

    edits = []
    measures = []
    changes = []
    initial = {}
    regressions = []
    targets = []
    if teacher.DONE.is_file():
        saved = teacher.responses("test")
        targets = teacher.metrics(g.panel("test"), [r["answer"] for r in saved])["both"]

    def direct_results(role, variant):
        k = d.key(role, variant)
        cfg = d.config(role, variant)
        outcome = d.trials.replay_data(k, cfg, d.model(role, variant), d.FMT)
        info = read(d.tools.done(k))
        if info["digest"] != digest(outcome) or info["spec"] != cfg:
            raise ValueError("Changed tool trial")
        tools, routes, guard = outcome
        _, pairs, _ = d.pr.validate(guard, cfg["model"], "direct")
        return [
            d.trials.count_routes(routes),
            wins(tools["Compact-example"]["supplied"]["rows"]),
            wins(tools["Compact-example"]["independent"]["rows"]),
            {k for k, v in pairs.items() if v},
        ]

    for role in m.MODELS:
        for variant in d.VARIANTS:
            if variant != "original" and d.patch.marker(role, variant).is_file():
                d.verify_source(role, variant)
                entry = read(d.patch.marker(role, variant).parent / "change.json")
                stats = entry["stats"]
                edits.append(
                    row(
                        NAMES[role],
                        variant,
                        entry["config"]["spec"]["groups"],
                        f"{sum(x['norm'] ** 2 for x in stats) ** 0.5:.4f}",
                        f"{mean(x['spill'] for x in stats):.6f}",
                        *[f"{v:.5f}" for v in entry["distance"]],
                    )
                )
            for policy in d.POLICIES:
                file = d.path(role, variant, policy)
                if not file.is_file():
                    continue
                record = read(file)
                counts = d.checked(record, d.spec(role, variant, policy))
                solved = {
                    uid
                    for q, (uid, answer, _, finished) in zip(
                        g.panel("test"), record["rows"], strict=True
                    )
                    if finished and answer == q.gold
                }
                if len(solved) != counts["right"]:
                    raise ValueError("Inconsistent score")
                if variant == "original":
                    initial[role, policy] = solved
                elif (role, policy) in initial:
                    changes.append(
                        row(
                            NAMES[role],
                            variant,
                            policy,
                            *decision_change(initial[role, policy], solved),
                        )
                    )
                measures.append(
                    row(
                        NAMES[role],
                        variant,
                        policy,
                        f"{record['spec']['model']['bytes']:,}",
                        f"{sum(record['buffers'].values()):,.0f}",
                        f"{record['seconds']:.1f}",
                        counts["right"],
                        counts["flip"],
                        counts["stable"],
                        len(counts["both"]),
                        len(set(targets) - set(counts["both"]))
                        if teacher.DONE.is_file()
                        else "–",
                    )
                )
            if variant != "original" and d.tools.done(d.key(role, variant)).is_file():
                before = direct_results(role, "original")
                after = direct_results(role, variant)
                regressions.append(
                    row(NAMES[role], variant, *d.trace.transfer_counts(before, after))
                )
    out = []
    if edits:
        out += [
            "### Did the physical weight change spare unrelated inputs?",
            "",
            "Each row has passed independent reload and rollback. Norm is the total Frobenius norm after BF16 rounding. Spill is the average relative output change at the four projections on the protected inputs. Total variation measures next-token changes at the end of each prompt, first on the protected inputs and then on separate examples. Small changes alone cannot establish that answers survived.",
            "",
            "| Source | Edit | Fit groups | Norm | Spill | Protected | Separate |",
            "|---|---|---:|---:|---:|---:|---:|",
            *edits,
            "",
        ]
    if measures:
        out += [
            "### Can the reloaded student reverse only the right decisions?",
            "",
            "Direct gets 24 tokens. Reserve gets the same 768-token cap as the teacher with an answer deadline. No demonstrations, tools or candidate masks are used. Missed counts complete groups solved by the teacher alone. Seconds cover generation on the 96 questions and MiB sums the reported Q4 model, compute and cache buffers.",
            "",
            "| Size | Edit | Mode | Bytes | MiB | Seconds | Right /96 | Flip /24 | Stable /24 | Both /24 | Missed |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *measures,
            "",
        ]
    if changes:
        out += [
            "At each size and budget we match individual correct replies against the original. Gains in the last three columns use the six groups of related clue structures. Intervals resample those groups 2,000 times and are exploratory. A uniform guess among the four letters would average 24 of 96 replies.",
            "",
            "| Size | Edit | Mode | Kept | Lost | New | Groups improved /6 | Net pp | 95% interval |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
            *changes,
            "",
        ]
    if regressions:
        out += [
            "### Which prior decisions survived the logic edit?",
            "",
            "Each group of three columns counts retained, lost and newly correct decisions relative to the original file at the same width. All calls have 24 tokens. Reading supplies the sources. Research requires independent tool calls. Both use the shorter instructions and an example.",
            "",
            "| Size | Edit | Routes kept | Lost | New | Reading kept | Lost | New | Research kept | Lost | New | Pairs kept | Lost | New |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *regressions,
            "",
        ]
    return out


def position_report():
    import logic_deploy as d
    from logic_locality import summarize

    rows = []
    for role in m.MODELS:
        for variant in d.patch.VARIANTS:
            file = d.patch.marker(role, variant)
            if not file.is_file():
                continue
            d.verify_source(role, variant)
            meta = read(file.parent / "change.json")
            a, b, c, e, *scores = summarize(meta["locality"])
            rows.append(
                row(NAMES[role], variant, a, b, c, e, *[f"{v:+.4f}" for v in scores])
            )
    if not rows:
        return []
    return [
        "### Where does the weight edit change the decision?",
        "",
        "We replay the edit on the 72 replication prompts with all 16 combinations of positions. Right counts first tokens, using the whole vocabulary. All four counts groups with four correct first tokens. Delta is the change in the difference between the model’s response to the relevant clue and its response to the same clue under the stable condition. The last four columns allocate this change by averaging over every order of enabling the four sets of positions. The separately reloaded weights must reproduce all final logits under the complete intervention.",
        "",
        "| Student | Edit | Prior /72 | Right /72 | Prior /18 | All four /18 | Delta | Letter | Count | End | Other |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def live_scores(role, mode):
    data = read(live.path(role, mode))
    _, pairs, groups = live.check(data, live.spec(role, mode))
    scores = {k: {uid for uid in group if pairs[uid]} for k, group in groups.items()}
    scores["game"] = {g["uid"] for g in data["games"] if g["correct"]}
    return scores, data


def compare_retention(before, after, leader):
    if set(before) != set(after) or set(leader) != set(before):
        raise ValueError("Unmatched capabilities")
    return {
        k: (
            len(before[k] & after[k]),
            len(before[k] - after[k]),
            len(after[k] - before[k]),
            len(leader[k] - after[k]),
            len(leader[k] & before[k] - after[k]),
            len(leader[k] & after[k] - before[k]),
        )
        for k in before
    }


def policy_report():
    from reasoning_guard_report import TITLES

    rows = []
    details = []
    teacher_scores = None
    originals = {}
    for role, (src, variant) in live.LOGIC.items():
        if not live.path(role, "reserve").is_file():
            continue
        if teacher_scores is None:
            teacher_scores, _ = live_scores("teacher", "ordinary")
        if src not in originals:
            originals[src] = live_scores(
                "core" if src == "parent" else "small", "reserve"
            )[0]
        after, record = live_scores(role, "reserve")
        transitions = compare_retention(originals[src], after, teacher_scores)
        figures = [
            sum(v[i] for k, v in transitions.items() if k != "game") for i in range(6)
        ]
        rows.append(
            row(
                NAMES[src],
                variant,
                *figures[:4],
                *transitions["game"][:4],
                f"{sum(x for x, _ in record['calls']):.1f}",
                f"{sum(record['buffers'].values()):,.0f}",
            )
        )
        for k, values in transitions.items():
            details.append(row(NAMES[src], variant, TITLES[k], *values))
    if not rows:
        return []
    return [
        "### Does the edit preserve performance with an answer deadline?",
        "",
        "Each edited Q4 file receives the same 112 pairs and 24 games as its source, with 768 tokens per response and the same answer deadline. Kept, lost and new refer to the starting file. Missed counts the 120B teacher’s successes absent after editing. Pairs and games remain separate. Seconds are generation time. MiB sums model, compute and cache buffers.",
        "",
        "| Source | Edit | Pairs kept | Lost | New | Missed | Games kept | Lost | New | Missed | Seconds | MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The last two columns below restrict losses and gains to cases the teacher solved. Changes on one capability cannot compensate for losses on another.",
        "",
        "| Source | Edit | Capability | Kept | Lost | New | Missed | Teacher solved and lost | Teacher solved and gained |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *details,
        "",
    ]
