"""Teacher comparisons and scale costs for the complete response experiment."""

import dense_action_broad as broad
import dense_action_parent as parent
import dense_action_trial as tr
import dense_copy_report as contrast
import dense_place_report as place
import dense_request_report as request
import dense_split_broad as second
import dense_split_trial as split
import dense_turn_trial as turns
from followups import row

ref, t, f = contrast.ref, tr.t, tr.f


def part(keys, test):
    return {key for key in keys if (key[0] >= 8) == test}


def counts(rows):
    groups = [0, 0, 0, 0]
    for q, answer in zip(t.b.cases.cases(), rows, strict=True):
        if q["identity"] < 8:
            continue
        choice, cited, ok = t.b.cases.score(q, answer, 24)
        if not choice:
            groups[0] += 1
        else:
            groups[1] += choice == q["gold"]
            groups[2] += cited
            groups[3] += ok
    return groups


def drop_one(new, old):
    return min(
        sum(k[0] != i for k in new) - sum(k[0] != i for k in old) for i in range(8, 12)
    )


def components(rows):
    result = []
    for q, response in zip(t.b.cases.cases(), rows, strict=True):
        if q["identity"] < 8:
            continue
        choice, cited, solved = t.b.cases.score(q, response, 24)
        verdict = choice == q["gold"]
        if solved != (cited and verdict):
            raise ValueError("Inconsistent component scores")
        result.append((choice, verdict, cited))
    return result


def switches(before, after):
    """Assign each paired gain or loss to the failing component of the worse reply."""
    counts = [[0] * 4 for _ in range(2)]
    changed = 0
    for old, new in zip(before, after, strict=True):
        changed += old[0] != new[0]
        a, b = all(old[1:]), all(new[1:])
        if a == b:
            continue
        choice, right, cited = new if a else old
        index = 0 if choice is None else 1 if cited else 2 if right else 3
        counts[int(a)][index] += 1
    if sum(counts[0]) - sum(counts[1]) != sum(all(v[1:]) for v in after) - sum(
        all(v[1:]) for v in before
    ):
        raise ValueError("Incomplete paired changes")
    return changed, *counts[0], *counts[1]


def fit():
    lines = []
    for k in (*f.ac.FILES, parent.KEY):
        method = parent.stages()[1] if k == parent.KEY else f
        if not method.marker(k).is_file():
            continue
        data = method.checked(k)
        for name in (*f.RULES, f.PAD):
            rec = data["edits"][name]
            lines.append(
                row(
                    k,
                    name,
                    f"{data['logit_error']:.4f}",
                    *(
                        f"{rec[j]:.5f}"
                        for j in ("fit_error", "rounding_error", "guard")
                    ),
                    rec["parameters"],
                    rec["bytes"],
                )
            )
    if not lines:
        return []
    return [
        "**Learning all fields of an action.** [Fit a final projection](ACTIVATIONS.md#can-a-compact-student-learn-the-decision-and-the-citation-together) on eight training exhibits. The fifteen outputs cover the verdict words, ten digits, space, decimal point and end token. Both verdict prefixes lead to the same correct citation. Fit measures the root mean squared error of the requested changes. Reconstruction checks the original logits against the measured residual. Rounding and Guard give maximum absolute changes after half-precision storage versus the intended write and versus zero on protected histories. These local checks hold the final normalization scale fixed.",
        "",
        "Joint uses the deliberating teacher at the opening and teaches every subsequent token. Opening gives the subsequent positions zero targets. Direct and Shuffle keep the same citation training but use the direct or permuted openings. Pad adds capacity without learning. All five use rank 32 at layer 25. Original and Restore use rank four.",
        "",
        "| File | Rule | Reconstruction | Fit | Rounding | Guard | Parameters | Bytes |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def runs(panel):
    active = {
        k: [
            arm
            for runner in ((parent.stages()[2],) if k == parent.KEY else (tr, split))
            for arm in runner.f.ARMS
            if runner.marker(k, arm, panel).is_file()
        ]
        for k in (*f.ac.FILES, parent.KEY)
    }
    if not any(active.values()):
        return []
    teachers = contrast.teachers(panel)
    rows, transfer, miss, costs, paired = [], [], [], [], []
    breakdown = []
    matched = {}
    for k, arms in active.items():
        if not arms:
            continue
        before = None
        results = {}
        replies_by_arm = {}
        for arm in ("original", *arms):
            runner = (
                parent.stages()[2]
                if k == parent.KEY
                else (tr if arm in f.ARMS else split)
            )
            cfg, data, res = (
                tr.prior.checked(k, panel)
                if arm == "original"
                else runner.checked(k, arm, panel)
            )
            scores = contrast.scores(panel, res)
            if arm == f.JOINT:
                matched[k] = scores
            if before is None:
                before = scores
            costs.extend(ref.expense(k, arm, cfg, data, panel))
            for key, (items, groups) in scores.items():
                old = before[key][0]
                if panel == t.BOUND:
                    replies = data["trials"][t.FIRST]["rows"]
                    replies_by_arm[arm] = components(replies)
                    if arm == "original":
                        raw = replies
                    changed = sum(
                        a != b for a, b in zip(replies[160:], raw[160:], strict=True)
                    )
                    old, prev = (part(x, True) for x in before[key])
                    hits, got = part(items, True), part(groups, True)
                    results[arm] = got
                    failures = counts(replies)
                    if failures[-1] != len(hits) or failures[2] != len(
                        part(res["boundary"]["grounded"], True)
                    ):
                        raise ValueError("Different full-response counts")
                    rows.append(
                        row(
                            k,
                            arm,
                            len(part(items, False)),
                            len(part(groups, False)),
                            *failures,
                            len(got),
                            len(hits - old),
                            len(old - hits),
                            len(got - prev),
                            len(prev - got),
                            changed,
                        )
                    )
                    items, groups = hits, got
                else:
                    transfer.append(
                        row(
                            k,
                            arm,
                            key,
                            len(items),
                            len(groups),
                            len(items - old),
                            len(old - items),
                        )
                    )
                for cap, sets in teachers.items():
                    gold, complete = sets[key]
                    if panel == t.BOUND:
                        gold, complete = part(gold, True), part(complete, True)
                    miss.append(
                        row(
                            k,
                            arm,
                            key,
                            cap,
                            len(gold),
                            len(gold - items),
                            len(complete),
                            len(complete - groups),
                        )
                    )
        for proposal, controls in (
            (f.JOINT, ("original", f.OPEN, f.DIRECT, f.SHUFFLE, f.PAD)),
            (
                split.f.SPLIT,
                ("original", f.JOINT, split.f.LEVEL, split.f.SIGN, split.f.SHUFFLE),
            ),
        ):
            for control in controls:
                if {proposal, control} <= replies_by_arm.keys():
                    breakdown.append(
                        row(
                            k,
                            proposal,
                            control,
                            *switches(
                                replies_by_arm[control], replies_by_arm[proposal]
                            ),
                        )
                    )
        if f.JOINT in results:
            here = results[f.JOINT]
            for rule, there in results.items():
                if rule != f.JOINT:
                    paired.append(
                        row(
                            k,
                            rule,
                            len(here - there),
                            len(there - here),
                            *(
                                sum(k[0] == i for k in here)
                                - sum(k[0] == i for k in there)
                                for i in range(8, 12)
                            ),
                            drop_one(here, there),
                        )
                    )
    sections = []
    if parent.KEY in matched:
        sections.extend(control_table(matched, panel))
    if rows:
        sections.extend(
            [
                "**Can the file generate a complete decision unaided?** The first eight exhibits contain 160 fitting questions and 40 groups. The last four contain 80 development questions and 20 groups. Each group requires both wordings and both distractors. All columns after the fitting scores use only those last four exhibits. Invalid means no parseable final decision. Verdict and Cited count each component separately. Correct requires both. Gains, losses and changed replies compare with the original file of that width, with 24 tokens per action.",
                "",
                "| File | Rule | Fit /160 | Fit groups /40 | Invalid | Verdict | Cited | Correct | Groups | Gained | Lost | Groups gained | Groups lost | Changed |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
            ]
        )
    if paired:
        sections.extend(
            [
                "Changes in complete check groups for Joint against each control. The four columns give the net change by exhibit, in held-out order. Minimum gives the smallest net gain remaining when one entire exhibit is excluded. Zero or negative fails the consistency check.",
                "",
                "| File | Control | Gained | Lost | A | B | C | D | Minimum |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *paired,
                "",
            ]
        )
    if breakdown:
        sections.extend(
            [
                "**What changed on the same questions?** Each comparison uses the same 80 check cases. Switched counts changes between YES, NO and no valid submission. For newly solved items, classify what was wrong in the control. For losses, classify what is wrong in the proposed edit. V means only the verdict was wrong, C means only the citation was wrong and Both requires a valid reply with two errors. Invalid is separate.",
                "",
                "| File | Edit | Control | Switched | Gain invalid | Gain V | Gain C | Gain both | Loss invalid | Loss V | Loss C | Loss both |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *breakdown,
                "",
            ]
        )
    if transfer:
        sections.extend(
            [
                "**Transfer without further fitting.** Search requires choosing and completing requests. Reading gives the evidence directly. Cold changes the measurements. Month tests which of two observations the student uses. Gains and losses are relative to the original file of that width.",
                "",
                "| File | Rule | Task | Correct | Groups | Gained | Lost |",
                "|---|---|---|---:|---:|---:|---:|",
                *transfer,
                "",
            ]
        )
    return [
        *sections,
        "Lost counts questions or complete groups that the teacher solved and this student missed. Teacher cap is the response token budget.",
        "",
        "| File | Rule | Task | Teacher cap | Teacher | Lost | Teacher groups | Groups lost |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *miss,
        "",
        *ref.cost_table(costs),
    ]


def control_table(matched, panel):
    comparison = []
    for k, results in matched.items():
        if k == parent.KEY:
            continue
        for task, scores in results.items():
            for label, w, s in zip(
                ("Items", "Groups"), matched[parent.KEY][task], scores, strict=True
            ):
                if panel == t.BOUND:
                    w, s = part(w, True), part(s, True)
                comparison.append(
                    row(
                        k,
                        task,
                        label,
                        len(w),
                        len(s),
                        len(s & w),
                        len(s - w),
                        len(w - s),
                    )
                )
    if not comparison:
        return []
    return [
        "**Given the same training, what does narrowing cost?** Both the [uncut control](ACTIVATIONS.md#what-does-the-same-teacher-add-before-compression) and each compact file get Joint training from the same teacher responses. Comparisons use the last four exhibits. Changes count gains and losses from the trained wide student.",
        "",
        "| File | Task | Unit | Wide | Compact | Shared | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *comparison,
        "",
    ]


def unrelated(broad=broad, correction=False):
    active = [
        (k, arm)
        for k in (request.f.FILES if correction else broad.f.ac.FILES)
        for arm in broad.ARMS
        if broad.marker(k, arm).is_file()
    ]
    if not active:
        return []
    ds = broad.h.f.dataset()
    teacher = broad.h.f.teacher(ds)
    rows, costs = [], []
    for k, arm in active:
        if correction:
            _, baseline, original = request.trial.broad.checked(k, f.JOINT, ds)
        else:
            _, baseline, original = broad.base.checked(k, ds)
        old = ref.card.r.broad.stable(baseline, original, ds[0][0])[0]
        cfg, trial, data = broad.checked(k, arm, ds)
        hits, unstable, games = ref.card.r.broad.stable(trial, data, ds[0][0])
        for task, gold in teacher.items():
            rows.append(
                row(
                    k,
                    arm,
                    task,
                    len(hits[task]),
                    *ref.compare(gold, old[task], hits[task]),
                )
            )
        for order in broad.p.ORDERS:
            costs.append(
                row(
                    k,
                    arm,
                    order,
                    unstable,
                    games,
                    cfg["parameters"],
                    cfg["bytes"],
                    *ref.card.r.broad.r.parallel.cost(data[order]),
                )
            )
    return [
        "**Reasoning and play after correcting tool choices.** Compare retention of teacher successes on 112 pairs and 24 games with Joint at the same width."
        if correction
        else "**Independent reasoning and play after learning citations.** Count stable results on 112 pairs and 24 games. Changes refer to the teacher's solved subset relative to the original file of that width.",
        "",
        "| File | Rule | Task | Solved | Teacher | Kept | Missed | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "| File | Rule | Order | Unstable pairs | Unstable games | Parameters | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


def diagnostic():
    z = split.f
    lines = []
    for k in f.ac.FILES:
        if not z.marker(k).is_file():
            continue
        doc = z.checked(k)
        lines.append(row(k, f.JOINT, *doc["before"], "–"))
        for arm in z.RULES:
            data = doc["edits"][arm]
            lines.append(row(k, arm, *data["approx"], f"{data['drift']:.5f}"))
    if not lines:
        return []
    return [
        "**Can a verdict win against the lookup actions?** [Separate the common shift from the difference](ACTIVATIONS.md#does-separating-the-decision-to-answer-from-the-polarity-improve-the-small-export) at the first token. Split fits both. Level fits only the common shift and Sign only the difference. Random holds the common shift fixed and permutes the signs. Reopen reloads the original file. All citation directions are unchanged from Joint.",
        "",
        "Approximation on the 160 fitting prompts using the stored weights and the first prefix per question. Polarity counts correct YES versus NO choices. Reached counts cases where the higher of these two edited scores reaches or exceeds the original top logit. Both counts the intersection. This holds all other scores and the final normalization scale fixed. Guard is the largest absolute estimated shift among the fifteen readouts on the 96 earlier histories. Compare with actual generation below.",
        "",
        "| File | Rule | Polarity | Reached | Both | Guard |",
        "|---|---|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def report():
    return [
        *fit(),
        *diagnostic(),
        *runs(t.BOUND),
        *runs(t.TRANSFER),
        *unrelated(),
        *unrelated(second),
        *unrelated(parent.stages()[3]),
        *place.report(),
        *request.report(),
        *unrelated(request.trial.stages()[1], correction=True),
        *request.report(turns.trial()),
        *unrelated(turns.trial().stages()[1], correction=True),
    ]
