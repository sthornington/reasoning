"""Report causal repairs, training cost and teacher overlap after deployment."""

from statistics import mean

import rule_anchor_report
import rule_recover_holdout as holdout
import rule_recover_trial as trial
import rule_sequence_games as games
import rule_transfer_work
from followups import row
from width_study import read

m, fit = trial.m, trial.fit


def numbers(indices):
    return ", ".join(str(i) for i in indices)


def mapping():
    rows, sites, single = [], [], []
    for k in m.BASES:
        if not m.marker(k).exists():
            continue
        data, scores = m.checked(k)
        keep = m.config(k)["keep"]
        for i in range(m.first_gap(keep), len(keep)):
            single.append(
                row(
                    k,
                    keep[i],
                    *(f"{x:.4f}" for vals, d in scores for x in (*d[i], vals[i])),
                )
            )
        for split, raw, (values, changes) in zip(
            ("Select", "Check"), data["splits"], scores, strict=True
        ):
            for method, ids in data["sites"].items():
                sites.append(
                    row(
                        k,
                        split,
                        method,
                        numbers(keep[i] for i in ids),
                        f"{mean(changes[i][0] for i in ids):.4f}",
                        f"{mean(changes[i][1] for i in ids):.4f}",
                        f"{mean(values[i] for i in ids):.4f}",
                    )
                )
            for skill, r in raw.items():
                rows.append(
                    row(
                        k,
                        split,
                        skill,
                        r["positions"],
                        r["agree"],
                        f"{r['loss_error']:.4f}",
                        f"{r['parent']:.4f}",
                        f"{r['loss']:.4f}",
                        *(
                            f"{mean(r['loss'] - r['effects'][i][0] for i in data['sites'][method]):.4f}"
                            for method in m.METHODS
                        ),
                    )
                )
    if not rows:
        return []
    return [
        "### Can intact activations rescue a reduced model’s next decision?",
        "",
        "The [intervention](ACTIVATIONS.md#can-repairing-the-surviving-blocks-recover-whole-decisions) supplies a single retained feed-forward output at response prediction positions. It measures the change in correct token loss, in nats. Each site is tested on its own. Positive values mean the matching intact activation helped. Baseline compares with the unedited reduced file. Other compares with a different example of the same skill at the same perturbation size before rounding. Selection uses the smaller of the two gains within each skill, averaged equally across skills. The second panel reuses the locked sites.",
        "",
        "| File | Split | Placement | Original blocks | Baseline | Other | Selection score |",
        "|---|---|---|---|---:|---:|---:|",
        *sites,
        "",
        "The first seven blocks have identical activations in both models. The table lists every remaining survivor by its original number. The score averages the smaller gain within each skill. It can be negative even if both overall gains are positive.",
        "",
        "| File | Block | Select baseline | Select other | Select score | Check baseline | Check other | Check score |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *single,
        "",
        "The BF16 reconstruction reads the deployed tensors. Native agreement counts equal leading tokens with the actual reduced GGUF on the same verified prefixes. Error is the mean absolute difference in target loss from native inference. Parent and Reduced are unedited losses in BF16. The three gains average the individual baseline comparisons for the sites in each placement.",
        "",
        "| File | Split | Skill | Tokens | Native agreement | Error | Parent | Reduced | Mapped | Random | Spread |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def panels(k, panel, files):
    from rule_joint_report import categories

    t, y = trial.t, trial.year
    if panel == "year":
        group = y.other.categories
        teacher = group(y.other.season.checked("teacher")[0]["teacher"])
        intact = group(y.checked("repeat", read(t.isolate.DONE)["files"]))
        base = group(y.checked(k, files))
        return group, teacher, intact, base, ("Both Search", "Both Read")

    def group(x):
        return categories(panel, x)

    teacher = group(t.b.teacher(panel))
    intact = group(t.original(panel)[0])
    base = group(t.checked(k, panel, files)[0])
    return (
        group,
        teacher,
        intact,
        base,
        ("All searches", "All readings") if panel == "direct" else tuple(teacher),
    )


def by_topic(k, panel, labels, teacher, reference, observed):
    from rule_family_stats import grouped
    from rule_joint_report import families

    rows = []
    for j, label in enumerate(labels):
        groups = families(panel, reading=bool(j))
        target = teacher[label][1]
        for method, result in observed.items():
            current = result[label][1] & target
            alternatives = {"intact": reference}
            control = (
                "random" if method == "mapped" else fit.opening.PLACEMENTS.get(method)
            )
            if control in observed:
                alternatives[control] = observed[control]
            for name, base in alternatives.items():
                old = base[label][1] & target
                gains, losses, better, worse, ties, p = grouped(groups, old, current)
                rows.append(
                    row(
                        k,
                        panel,
                        label,
                        name,
                        method,
                        len(old),
                        len(current),
                        gains,
                        losses,
                        better,
                        worse,
                        ties,
                        f"{p:.4f}",
                    )
                )
    return rows


def first_moves(records, questions):
    if not records:
        raise ValueError("Missing decisions")
    counts = [0] * 8
    for r, q in zip(records, questions, strict=True):
        if r["uid"] != q["uid"]:
            raise ValueError("Misaligned feedback")
        action, name = r["actions"][0][:2]
        counts[0] += action == "facts"
        counts[1] += action == "web"
        counts[2] += action == "answer"
        counts[3] += action not in ("answer", "facts", "web")
        counts[4] += (
            q["need"] in ("both", "catalog") and action == "facts" and name == q["name"]
        )
        counts[5] += q["need"] == "web" and action == "web" and name == q["month"]
        counts[6] += q["need"] == "web"
        counts[7] += q["need"] == "read" and action == "answer"
    return counts


def starts(k, method, panel):
    doc = read(trial.marker(k, method, panel))["data"]
    if panel == "direct":
        tasks = (trial.c.g.t.task.panel(), trial.c.g.panel())
    else:
        season = trial.year.other.season
        tasks = tuple(season.panel(season.b.load(), label) for label in season.LABELS)
    return [
        row(k, panel, name, method, len(q), *first_moves(doc[phase]["rows"], q))
        for name, phase, q in zip(("A", "B"), ("first", "second"), tasks, strict=True)
    ]


def lengths(name, doc):
    replies = doc["rows"]
    if len(replies) != 112:
        raise ValueError("Unexpected question count")
    calls = [v for _, batch in doc["calls"] for v in batch]
    if [r["length"] for r in replies] != [n for n, _ in calls[:112]]:
        raise ValueError("Timing misalignment")
    return row(
        name,
        sum(r["done"] for r in replies),
        sum(r["correct"] for r in replies),
        sum(state == "limit" for _, state in calls[:112]),
        f"{sum(r['length'] for r in replies):,}",
        len(calls) - 112,
        f"{sum(n for n, _ in calls):,}",
    )


def deployment():
    rows, training, costs = [], [], []
    grouped = []
    diagnostic = []
    tokens = []
    actions = []
    for k in m.BASES:
        if not fit.marker(k).exists():
            continue
        files = read(m.large.DONE)["files"]
        parent = files[k]
        adapters = fit.checked(k)
        if fit.marker(k, "open").exists():
            adapters.update(fit.checked(k, family="open"))
        if k == "sequence4" and fit.marker(k, "self").exists():
            adapters.update(fit.checked(k, family="self"))
        for method, rec in adapters.items():
            size = rec["bytes"] + parent["bytes"]
            losses = rec["losses"]
            training.append(
                row(
                    k,
                    method,
                    f"{rec['parameters']:,}",
                    f"{rec['bytes']:,}",
                    f"{parent['parameters'] + rec['parameters']:,}",
                    f"{size:,}",
                    f"{100 * (1 - size / m.large.f.fit.PARENT_BYTES):.2f}%",
                    *(
                        f"{mean(s[j] for s in block):.3f}"
                        for block in (losses[:5], losses[-5:])
                        for j in (0, 1)
                    ),
                )
            )
        for panel in trial.PANELS:
            if panel in trial.live.PANELS:
                for reset in trial.BACK:
                    if reset in (trial.SELF_RESET, trial.ROLLBACK["stage"]) and k != "sequence4":
                        continue
                    if trial.marker(k, reset, panel).exists():
                        trial.checked(k, reset, panel)
            methods = [a for a in adapters if trial.marker(k, a, panel).exists()]
            if not methods:
                continue
            if panel == "fresh":
                tasks = trial.c.fresh.panel()
                diagnostic.append(
                    games.fresh_row(k, read(trial.reference(k, panel)), *tasks)
                )
                if not tokens:
                    for source in ("teacher", trial.t.j.wide.MODEL):
                        tokens.append(
                            lengths(source, read(trial.c.fresh.marker(source)))
                        )
                tokens.append(lengths(k, read(trial.reference(k, panel))))
            group, teacher, intact, base, labels = panels(k, panel, files)
            observed = {}
            for method in methods:
                result, (seconds, buffers) = trial.checked(k, method, panel)
                if panel in trial.live.PANELS:
                    actions.extend(starts(k, method, panel))
                if panel == "fresh":
                    tokens.append(
                        lengths(k + " " + method, read(trial.marker(k, method, panel)))
                    )
                    diagnostic.append(
                        games.fresh_row(
                            k + " " + method,
                            read(trial.marker(k, method, panel)),
                            *tasks,
                        )
                    )
                deployed = group(result)
                observed[method] = deployed
                costs.append(
                    row(
                        k,
                        method,
                        panel,
                        f"{seconds:.2f}",
                        f"{buffers['adapter']:.2f}",
                        f"{sum(buffers.values()):,.2f}",
                    )
                )
                for label in labels:
                    n, b, z, g, l, goal, hit, miss, won, lost = trial.t.b.compare(
                        teacher[label], base[label], deployed[label]
                    )
                    rows.append(
                        row(
                            k,
                            panel,
                            method,
                            label,
                            n,
                            len(intact[label][1]),
                            b,
                            z,
                            g,
                            l,
                            goal,
                            hit,
                            miss,
                            won,
                            lost,
                        )
                    )
            if panel in trial.live.PANELS:
                grouped.extend(by_topic(k, panel, labels, teacher, intact, observed))
    if not training:
        return []
    lines = [
        "### What can the smaller files recover from teacher demonstrations?",
        "",
        "Each placement gets the same 44 updates and 737,280 trainable parameters. Mapped and Random allocate rank 16 to four projections. Spread uses rank four at sixteen projections. The GGUF adapter stays separate. Totals count both files, including padding. Losses average the first and last five training steps. The work and answer parts of each reasoning example get equal weight. Lower training loss alone cannot establish retention.",
        "",
        "| File | Placement | Added parameters | Added bytes | Total parameters | Total bytes | Saved | Tool start | Reason start | Tool end | Reason end |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *training,
        "",
    ]
    if rows:
        lines.extend(
            [
                "The models act independently without interventions. Direct uses the two offline catalogs, Year requires success under both phrasings on alternate records, and Fresh is the reused paired reasoning and game panel. Gained and Lost refer to the unedited smaller file. Kept and Missed divide the 120B teacher’s successes. The final columns restrict changes to those successes.",
                "",
                "| File | Panel | Placement | Skill | Cases | Intact | Reduced | Edited | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
                "Seconds sum inference calls across each workload, excluding loading. Buffers include model, adapter, compute and KV allocations on the server.",
                "",
                "| File | Placement | Panel | Seconds | Adapter MiB | Buffers MiB |",
                "|---|---|---|---:|---:|---:|",
                *costs,
                "",
            ]
        )
    if diagnostic:
        lines.extend(
            [
                "The game diagnostic requires two valid tests before inspecting the order. Spaces and Separators are the same checks used for the smaller cuts above. The arithmetic columns score single questions before pairing.",
                "",
                "| File | Two tests /12 | Strict /12 | Spaces /12 | Separators /12 | Finished /16 | Integer /16 | Correct /16 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
                *diagnostic,
                "",
                "Each of the 112 unaided questions counts individually. Work limit counts student replies that reached the 741-token boundary. The teacher uses native generation. Game turns can fall below 36 after a failed move. All tokens includes game turns.",
                "",
                "| File | Finished | Correct | Work limit | Question tokens | Game turns | All tokens |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *tokens,
                "",
            ]
        )
    if actions:
        lines.extend(
            [
                "The first four action counts cover all initial responses. Correct database and Correct web require the missing source and its correct argument. Needs web counts cases where the web call must come first. Answers on readings counts an immediate decision when all evidence was supplied, before checking that decision. A and B denote different catalogs in Direct and two wordings of the same cases in Year. The [opening comparison](ACTIVATIONS.md#does-the-order-of-teacher-actions-teach-the-wrong-first-move) changes the history of 44 training requests. Those follow-up placements carry the open prefix.",
                "",
                "| File | Panel | Set | Placement | Cases | Database | Web | Answer | Other | Correct database | Correct web | Needs web | Answers on readings /24 |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *actions,
                "",
            ]
        )
    if grouped:
        lines.extend(
            [
                "These comparisons restrict attention to the teacher’s successful decisions. Gains and losses count questions. Better, worse and tied count topics by net change. The exploratory two-sided p-value exchanges the two file labels within whole topics. It assumes exchangeability and has no correction for multiple comparisons.",
                "",
                "| File | Panel | Skill | Reference | Placement | Before | After | Gained | Lost | Better | Worse | Tied | Grouped p |",
                "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                *grouped,
                "",
            ]
        )
    return lines


def arithmetic():
    import rule_recover_prefix as prefix
    import rule_recover_repeat as repeat
    import rule_recover_residual as residual
    import rule_recover_self as study
    from rule_recover_steps import BASE

    rows = []
    names = [
        "teacher",
        trial.t.j.wide.MODEL,
        BASE,
        *m.METHODS,
        *fit.opening.PLACEMENTS,
        *study.SKILLS,
    ]
    for name in names:
        if name in names[:2]:
            path = trial.c.fresh.marker(name)
            if not path.exists():
                continue
            trial.c.fresh.checked(name)
        elif name == BASE:
            path = trial.reference(BASE, "fresh")
            if not path.exists():
                continue
            trial.t.checked(BASE, "fresh", read(m.large.DONE)["files"])
        else:
            path = trial.marker(BASE, name, "fresh")
            if not path.exists():
                continue
            trial.checked(BASE, name, "fresh")
        qs = [q for q in trial.c.fresh.panel()[0] if q.domain == "balance"]
        before = [r for r in read(path)["rows"] if r["domain"] == "balance"]
        if (
            len(qs) != 16
            or [q.uid for q in qs] != [r["uid"] for r in before]
            or any(
                int(a.answer) - int(b.answer) != 1
                for a, b in zip(qs[::2], qs[1::2], strict=True)
            )
        ):
            raise ValueError("Misaligned arithmetic")
        valid = delta = solved = 0
        for a, b in zip(before[::2], before[1::2], strict=True):
            solved += a["correct"] and b["correct"]
            if all(x["done"] and str(x["pred"]).lstrip("-").isdigit() for x in (a, b)):
                valid += 1
                delta += int(a["pred"]) - int(b["pred"]) == 1
        rows.append(
            row(
                name,
                valid,
                delta,
                solved,
                sum(v["correct"] for v in before),
                sum(v["length"] for v in before),
            )
        )
    lines = []
    if rows:
        lines = [
            "### Can a wrong total still move in the right direction?",
            "",
            "Each arithmetic pair raises just the last withdrawal by one. A decrease of one is necessary for both answers to be correct. It does not show that the starting total was right. These are the original 768-token unaided responses. The token count covers all sixteen questions.",
            "",
            "| File | Integer pairs /8 | Decreased by one | Correct pairs | Individual /16 | Tokens |",
            "|---|---:|---:|---:|---:|---:|",
            *rows,
            "",
        ]
    lines += prefix.steps.report() + prefix.report() + repeat.report()

    native = residual.native
    if not native.DONE.exists():
        return lines
    groups = native.checked()
    lines += [
        "### How much work could the intact student supply?",
        "",
        "The intact 3.22B student generated its own work on the same training questions. Only pairs with two voluntarily completed, correct answers were accepted. All six [training variants](ACTIVATIONS.md#can-a-smaller-file-perform-the-whole-calculation-on-its-own) retain the same final answer tokens and tool lessons. The totals below count work tokens on accepted pairs, excluding the closing marker. The intact student's answers were checked against the solver. The intermediate work can contain errors.",
        "",
        "| Skill | Accepted /44 | Original work tokens | Native work tokens |",
        "|---|---:|---:|---:|",
    ]
    lessons = fit.lessons.checked()
    for name, pairs in groups.items():
        idx = native.SKILLS[name]
        short = sum(t.index(35) for j in pairs for _, t in lessons[j][1][idx : idx + 2])
        lines.append(
            row(
                name,
                len(pairs),
                short,
                sum(len(v) for pair in pairs.values() for v in pair),
            )
        )
    lines.append("")
    if not residual.DONE.exists():
        return lines
    pick, splits = residual.checked()
    data = read(residual.DONE)["data"]
    lines += [
        "### At which gap does the next digit change?",
        "",
        "This [residual intervention](ACTIVATIONS.md#where-do-missing-blocks-change-the-next-digit) uses the intact student's prefixes from accepted arithmetic training pairs. Input covers the prompt before the work marker. Work covers the marker and all subsequent positions that predict a response token. The loss averages negative log probability in nats over digits within each question and then over questions. Gain is the reduction relative to the better of the unedited file and the displacement toward a different problem. A positive gain supports the intervention on these supplied prefixes. All groups are training examples.",
        "",
        "| Split | Questions | Digits | Block | Segment | Intact | Reduced | Same question | Different question | Gain | Selected |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for i, split in enumerate(splits):
        part = data[i::2]
        parent = mean(x for group in part for x in group["parent"])
        for (phase, site), (gain, base, same, other) in split.items():
            lines.append(
                row(
                    ["Select", "Check"][i],
                    len(part) * 4,
                    sum(g["digits"] for g in part),
                    site,
                    phase,
                    *(f"{x:.4f}" for x in (parent, base, same, other, gain)),
                    "Yes" if [phase, site] == pick else "",
                )
            )
    return [*lines, ""]


def report():
    return (
        mapping()
        + deployment()
        + arithmetic()
        + holdout.report()
        + rule_anchor_report.report()
        + rule_transfer_work.report()
    )
