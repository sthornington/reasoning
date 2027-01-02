"""Separate wrong, well-formed decisions from interface errors and budget exhaustion."""

import random

import dense_reasoning_binding_report as binding_report
import dense_reasoning_budget as b
import dense_reasoning_choice_report as choice
import dense_reasoning_close as close
import dense_reasoning_component_report as components
import dense_reasoning_cpu_report as on_cpu
import dense_reasoning_game_budget_report as game_budget
import dense_reasoning_group_report as grouped
import dense_reasoning_lattice_report as lattice
import dense_reasoning_live as live
import dense_reasoning_matrix_report as matrix_report
import dense_reasoning_native as native
import dense_reasoning_output_report as full_reply
import dense_reasoning_precision as files
import dense_reasoning_protect_report as protection
import dense_reasoning_reserve as reserve
import dense_reasoning_restore as restore
import dense_reasoning_rule_report as rule_report
import dense_reasoning_swap_report as swap_report
import dense_reasoning_write as edit
import dense_three_action_exit_report as prior
import dense_three_policy_controls as old
from dense_channel_report import table
from followups import row

q = b.q
TITLE = "**Can an uncut student keep more reasoning with the same token allowance?**"
ANCHOR = "can-an-uncut-student-keep-more-reasoning-with-the-same-token-allowance"
SECOND = "which-channels-need-more-precision-when-the-answer-changes"
OK, ROUTE, WRONG, LIMIT, FORMAT = range(5)
ROUTES = {q.SEARCH: ("LOOKUP A", "LOOKUP B"), q.PLAY: ("X", "Y")}


def student(role, mode):
    return b if mode == b.DIRECT else native.native(role)


def packed(mode):
    return files if mode == b.DIRECT else native.compressed()


def retired():
    return b.location(b.SMALL, b.FORMS[0], b.LONG).with_suffix(".progress")


def diagnostic():
    if not retired().exists():
        return []
    stage = b.stage(b.SMALL, b.FORMS[0])
    data = stage.STORE.load(retired(), stage.config(b.LONG))
    stage.validate(b.LONG, data, False)
    rows = data["opening"][:96]
    if len(rows) != 96:
        return []
    return [
        f"Preliminary 3B formatting check without the model’s supplied guidance. Among the first {len(rows)} arithmetic and order requests, {sum(v[-1] for v in rows)} stopped, {sum(not v[-1] for v in rows)} reached the cap, and {sum(bool(v[1]) for v in rows)} returned a readable final answer. This incomplete run is excluded from the comparisons.",
        "",
    ]


def milestones():
    yield retired()
    yield from reserve.milestones()
    yield live.DONE
    yield close.DONE
    yield edit.DONE
    yield from full_reply.milestones()
    yield from components.milestones()
    yield from on_cpu.milestones()
    yield from matrix_report.milestones()
    yield from grouped.milestones()
    yield from lattice.milestones()
    yield from choice.milestones()
    yield from rule_report.milestones()
    yield from protection.milestones()
    yield from binding_report.milestones()
    yield from game_budget.milestones()
    yield swap_report.analysis.DONE
    yield files.r.DONE
    yield restore.DONE
    for mode in b.ref.MODES:
        for arm in files.ARMS:
            yield packed(mode).marker(arm, mode)
    for s in old.p.TEST:
        yield old.marker(old.FULL, s)
        yield old.p.reference(s).marker(b.LONG)
    for mode in b.ref.MODES:
        for role in b.ROLES:
            yield student(role, mode).receipt(role, mode)
        for s in b.FORMS:
            yield b.test.cohort().reference(s).marker(mode)
            for role in b.ROLES:
                yield student(role, mode).location(role, s, mode)


def classify(reply, expected, allowed, wrong):
    text, _, done = reply
    if expected not in allowed:
        raise ValueError("Invalid target")
    if not done:
        return LIMIT
    text = text.strip()
    return OK if text == expected else wrong if text in allowed else FORMAT


def failures(cases, trial):
    """Follow an earned turn only. Do not infer what a failed search would have returned."""
    scores, opening, follow, _ = trial
    start = dict(zip(q.first(cases), opening, strict=True))
    end = dict(zip(q.advance(cases, opening), follow, strict=True))
    out = {}
    for case in cases:
        reply = start[case.system, case.user]
        key = (case.skill, case.pair, case.version)
        allowed = (
            ("A", "B")
            if case.skill == q.PLAY
            else ("YES", "NO", "UNKNOWN")
            if case.skill in (q.SEARCH, q.READ)
            else ("YES", "NO")
        )
        if case.move:
            gate = classify(reply, case.move, ROUTES[case.skill], ROUTE)
            if gate != OK:
                out[key] = gate
                continue
            reply = end[q.follow(case)]
        out[key] = classify(reply, case.target, allowed, WRONG)
    if {key: status == OK for key, status in out.items()} != {
        key: correct for key, (_, correct) in scores.items()
    }:
        raise ValueError("Failure analysis disagrees with strict scorer")
    return out


def partition(reference, traces):
    """Count each lost pair once. A valid wrong choice beats a simultaneous format miss."""
    classes = [set() for _ in range(5)]
    for k, i in reference:
        status = {trace[k, i, v] for trace in traces for v in (0, 1)}
        category = next((v for v in (ROUTE, WRONG, LIMIT, FORMAT) if v in status), OK)
        classes[category].add((k, i))
    return classes


def assessment(label, forms, panel, values, reference):
    right, pairs = prior.outcomes(values, forms, q.N)
    target, goal = prior.outcomes(reference, forms, q.N)
    traced = [failures(panel(s), values[s]) for s in forms]
    classes = partition(goal, traced)
    if classes[0] != goal & pairs:
        raise ValueError("Mismatched pair retention")
    calls = [r for s in forms for r in values[s][1] + values[s][2]]
    seconds = sum(values[s][3] for s in forms)
    summary = row(
        label,
        len(forms),
        len(calls),
        sum(r[1] for r in calls),
        sum(not r[2] for r in calls),
        f"{seconds:.1f}",
        len(right),
        len(target),
        len(target & right),
        len(target - right),
        len(pairs),
        len(goal),
        len(goal & pairs),
        len(goal - pairs),
    )
    skill, coverage = [], []
    for k in (*q.SKILLS, "all"):
        group = {(a, i) for a, i in goal if k == "all" or a == k}
        skill.append(
            row(label, len(forms), k, len(group), *(len(group & r) for r in classes))
        )
        if k != "all":
            count = lambda items, skill=k: sum(x[0] == skill for x in items)
            coverage.append(
                row(
                    label,
                    len(forms),
                    k,
                    count(right),
                    count(pairs),
                    count(pairs - goal),
                    sum(
                        v == LIMIT
                        for t in traced
                        for key, v in t.items()
                        if key[0] == k
                    ),
                )
            )
    return summary, skill, coverage


def records():
    if all(
        old.marker(old.FULL, s).exists() and old.p.reference(s).marker(b.LONG).exists()
        for s in old.p.TEST
    ):
        yield (
            "Earlier 3B direct",
            old.p.TEST,
            old.p.panel,
            {s: old.checked(old.FULL, s) for s in old.p.TEST},
            {s: old.p.reference(s).checked(b.LONG) for s in old.p.TEST},
        )
    panel = b.test.cohort()
    for name, check, at in [
        (
            "120B " + mode,
            lambda s, m=mode: panel.reference(s).checked(m),
            lambda s, m=mode: panel.reference(s).marker(m),
        )
        for mode in b.ref.MODES
    ] + [
        (
            b.NAMES[role] + " " + mode,
            lambda s, r=role, m=mode: student(r, m).checked(r, s, m),
            lambda s, r=role, m=mode: student(r, m).location(r, s, m),
        )
        for role in b.ROLES
        for mode in b.ref.MODES
    ]:
        forms = tuple(
            s
            for s in b.FORMS
            if at(s).is_file() and panel.reference(s).marker(b.LONG).is_file()
        )
        if forms:
            yield (
                name,
                forms,
                panel.panel,
                {s: check(s) for s in forms},
                {s: panel.reference(s).checked(b.LONG) for s in forms},
            )


def prefixes(forms):
    """Keep the earlier cumulative measurements visible as more runs finish."""
    for length in range(1, len(forms) + 1):
        yield forms[:length]


def report():
    totals, skills, costs, effects, all_pairs = [], [], [], [], []
    results = {}
    coverage = []
    for label, forms, panel, values, ref in records():
        groups = (forms,) if label.startswith("Earlier ") else prefixes(forms)
        for subset in groups:
            total, detail, items = assessment(label, subset, panel, values, ref)
            coverage.extend(items)
            totals.append(total)
            skills.extend(detail)
        results[label] = forms, values, ref
    if not totals:
        return []
    for name in ("120B", *b.NAMES.values()):
        left, right = (results.get(name + " " + mode) for mode in b.ref.MODES)
        if left and right:
            common = tuple(s for s in left[0] if s in right[0])
            for shared in prefixes(common):
                target = prior.outcomes(left[2], shared, q.N)[1]
                direct, longer = (
                    prior.outcomes(x[1], shared, q.N)[1] for x in (left, right)
                )
                a, both = direct & target, longer & target
                all_pairs.append(
                    row(
                        name,
                        len(shared),
                        len(direct),
                        len(longer),
                        *prior.difference(direct, longer, q.N),
                    )
                )
                effects.append(
                    row(
                        name,
                        len(shared),
                        len(target),
                        len(a),
                        len(both),
                        *prior.difference(a, both, q.N),
                    )
                )
    for role in b.ROLES:
        for mode in b.ref.MODES:
            if student(role, mode).receipt(role, mode).is_file():
                meta = student(role, mode).verified(role, mode)
                costs.append(
                    row(
                        b.NAMES[role],
                        mode,
                        meta["parameters"],
                        meta["weights"],
                        meta["peak"],
                    )
                )
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Each set contains 336 decisions and 168 pairs. One, two and three forms are cumulative, in order of evaluation. Right and pairs require success in every reported wording. The reference is always the 120B teacher with up to 768 tokens per turn. Direct uses 24 tokens. Each model makes its own moves. Calls and generated tokens include only reached turns. Times cover generation batches, including tokenization and decoding, and exclude loading. Earlier uses a separate two-wording set. Compare modes only on the same forms.",
        "",
        *table(
            "Model/Forms/Calls/Tokens/Limit/Seconds/Right/Teacher right/Kept/Lost/Pairs/Teacher pairs/Kept/Lost",
            totals,
            1,
        ),
        "Why a teacher pair was lost. First count any well-formed wrong opening move, then any well-formed wrong final choice, then any unfinished turn, then other malformed replies. Each pair appears once. Some failures overlap. A finished wrong choice survives a hypothetical repair confined to malformed or unfinished turns. This distinction does not identify which internal computation failed.",
        "",
        *table(
            "Model/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            skills,
            3,
        ),
        "Absolute scores include skills where the teacher solved no pairs. Each skill offers 48 decisions and 24 pairs. Extra counts pairs solved only by the model in this row relative to the deliberating teacher. A turn at the limit on a shared opening counts against both versions.",
        "",
        *table(
            "Model/Forms/Skill/Right/Pairs/Extra/Versions at limit across forms",
            coverage,
            3,
        ),
        "Switching from direct to deliberating on shared forms. Bootstrap limits cover the net change in retained teacher pairs, resampling the 24 family indices with all skills together 1,000 times. The prefix and budget change. Deliberating students also receive the model’s supplied formatting instructions and run in batches of 48. Direct students and the teacher run in batches of 24.",
        "",
        *table(
            "Model/Forms/Direct pairs/Deliberating pairs/Both/Gained/Lost/Net/Low/High",
            all_pairs,
            1,
        ),
        "Restricting the same comparison to pairs solved by the deliberating teacher makes its own losses zero by construction. Use the previous table to see all losses.",
        "",
        *table(
            "Model/Forms/Teacher pairs/Direct/Deliberating/Both/Gained/Lost/Net/Low/High",
            effects,
            1,
        ),
        *table(
            "Model/Mode/Parameters/Checkpoint bytes/Peak allocated CUDA bytes", costs, 2
        ),
        "Resource counts for completed student runs include the full BF16 checkpoint with its unused vision components. CUDA counts cover peak PyTorch allocation during loading and generation. They exclude driver and non-PyTorch allocations. These closed simulations measure specific decisions, including one-step lookup and play.",
        "",
        *diagnostic(),
        *reserve.report(),
        *precision(),
        *interventions(),
        *components.report(),
        *full_reply.report(assessment),
        *on_cpu.report(assessment),
        *matrix_report.report(assessment),
        *grouped.report(assessment),
        *lattice.report(assessment),
        *swap_report.report(),
        *lattice.training_report(assessment),
        *choice.report(assessment),
        *rule_report.report(assessment),
        *protection.report(assessment),
        *binding_report.report(assessment),
        *game_budget.report(),
    ]


def compare_change(panel, data):
    groups = {}
    for i, (skill, _) in enumerate(files.r.pairs(panel)):
        groups.setdefault(skill, []).append(i)
    high = data["18-sensitive"]
    control = data["18-random"]
    delta = [y - x for x, y in zip(high, control, strict=True)]
    rng = random.Random(70151)
    draws = sorted(
        sum(
            delta[i]
            for group in groups.values()
            for i in rng.choices(group, k=len(group))
        )
        / len(delta)
        for _ in range(2000)
    )
    rows = []
    for k, ix in groups.items():

        def gap(name, indices=ix):
            return sum(data["base"][i] - data["18-" + name][i] for i in indices) / len(
                indices
            )

        rows.append(
            row(panel, k, len(ix), *(f"{gap(name):.4f}" for name in files.r.ORDER))
        )
    return rows, row(
        panel,
        f"{sum(delta) / len(delta):.4f}",
        f"{draws[49]:.4f}",
        f"{draws[1949]:.4f}",
    )


def precision():
    r = files.r
    if not r.DONE.exists():
        return []
    data = r.checked()
    stats, scores, costs, detail, moves, controls = [], [], [], [], [], []
    for panel in (r.VERIFY, r.REPEAT):
        baseline = data[panel]["base"]
        for site in r.SITES:
            for name in r.ORDER:
                values = data[panel][f"{site}-{name}"]
                change = [x - y for x, y in zip(baseline, values, strict=True)]
                stats.append(
                    row(
                        panel,
                        site,
                        name,
                        len(baseline),
                        f"{sum(baseline) / len(baseline):.4f}",
                        f"{sum(change) / len(change):.4f}",
                        sum(x > 0 for x in change),
                        sum(x <= 0 < y for x, y in zip(baseline, values, strict=True)),
                        sum(y <= 0 < x for x, y in zip(baseline, values, strict=True)),
                    )
                )
    panel = b.test.cohort()
    for mode in b.ref.MODES:
        if not student(b.SMALL, mode).receipt(b.SMALL, mode).is_file():
            continue
        original = {
            s: student(b.SMALL, mode).checked(b.SMALL, s, mode) for s in b.FORMS
        }
        teacher = {s: panel.reference(s).checked(b.LONG) for s in b.FORMS}
        base = prior.outcomes(original, b.FORMS, q.N)[1]
        goal = prior.outcomes(teacher, b.FORMS, q.N)[1]
        sets = {}
        for arm in files.ARMS:
            if not packed(mode).marker(arm, mode).is_file():
                continue
            meta = packed(mode).validated(arm, mode)
            values = {s: packed(mode).stage(arm, s).checked(mode) for s in b.FORMS}
            label = arm + " " + mode
            summary, skills, _ = assessment(
                label, b.FORMS, panel.panel, values, teacher
            )
            scores.append(summary)
            detail.extend(skills)
            sets[arm] = prior.outcomes(values, b.FORMS, q.N)[1]
            moves.append(row(label, *prior.difference(base, sets[arm], q.N)))
            costs.append(
                row(
                    label,
                    meta["parameters"],
                    meta["weights"],
                    meta["package"],
                    meta["peak"],
                    f"{meta['load']:.2f}",
                )
            )
        if files.SENSITIVE in sets:
            for arm, pairs in sets.items():
                if arm != files.SENSITIVE:
                    controls.append(
                        row(
                            mode,
                            arm,
                            *prior.difference(
                                pairs & goal, sets[files.SENSITIVE] & goal, q.N
                            ),
                        )
                    )
    by_skill, intervals = [], []
    for panel in (r.VERIFY, r.REPEAT):
        items, effect = compare_change(panel, data[panel])
        by_skill.extend(items)
        intervals.append(effect)
    rollback = []
    if restore.DONE.exists():
        rollback = [
            row(form, *counts)
            for form, counts in zip(b.FORMS, restore.verified(), strict=True)
        ]
    return [
        "**Which channels need more precision when the answer changes?**"
        + f" [Protocol](ACTIVATIONS.md#{SECOND}).",
        "",
        f'<a id="{SECOND}"></a>',
        "",
        f"Ranked {r.WIDTH:,} channels in each of {r.DEPTH} layers using {len(r.pairs(r.TUNE))} pairs of different teacher replies. For each listed layer independently exchange {r.ACTIVE} final-position activations within each new pair. Drop measures the fall in mean preference for the teacher choices in logit units. Positive counts pairs whose preference falls. Up and down count changes across zero for the pair average. The original margins had to return exactly.",
        "",
        *table("Set/Layer/Channels/Pairs/Original/Drop/Positive/Up/Down", stats, 3),
        "Layer 18 stood out after inspecting both sets. Each row reports the preference drop. Intervals describe 2,000 resamples of pairs within each skill and do not account for selecting this layer.",
        "",
        *table("Set/Skill/Pairs/Sensitive/Quiet/Energy/Random", by_skill, 2),
        *table("Set/Sensitive minus random/Low/High", intervals, 1),
        "Physical files use five and three bits in the two halves of each feed-forward layer, or four throughout for uniform. Each file contains a full vocabulary and the same number of dense parameters. Inference re-expands all matrices to BF16. The runtime uses the text backbone without the vision components. Bytes cover the weight file and the package including configuration, tokenizer and checksum. The Python loader and dependencies are excluded. Peak covers PyTorch CUDA allocations during reload and use. Seconds here measure reload only.",
        "",
        *table(
            "Arm/Parameters/Weight bytes/Package bytes/Peak CUDA bytes/Seconds",
            costs,
            1,
        ),
        *table(
            "Arm/Forms/Calls/Tokens/Limit/Seconds/Right/Teacher right/Kept/Lost/Pairs/Teacher pairs/Kept/Lost",
            scores,
            1,
        ),
        *table(
            "Arm/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            detail,
            3,
        ),
        *table("Compared with original 3B/Both/Gained/Lost/Net/Low/High", moves, 1),
        *table(
            "Mode/Sensitive compared with on teacher pairs/Both/Gained/Lost/Net/Low/High",
            controls,
            2,
        ),
        *table(
            "Restoring original text weights/Identical openings of 288/All follow-ups identical/Identical scores of 336",
            rollback,
            1,
        ),
    ]


def interventions():
    if not edit.DONE.exists() and not live.DONE.exists() and not close.DONE.exists():
        return []
    forms = b.FORMS
    cohort = b.test.cohort()
    teacher = {s: cohort.reference(s).checked(b.LONG) for s in forms}
    totals, breaks, skills, effects, changes = [], [], [], [], []

    def summarize(label, values, baseline):
        result, missed, absolute = assessment(
            label, forms, cohort.panel, values, teacher
        )
        totals.append(result)
        breaks.extend(missed)
        skills.extend(absolute)
        source = prior.outcomes(baseline, forms, q.N)[1]
        after = prior.outcomes(values, forms, q.N)[1]
        changes.append(row(label, *prior.difference(source, after, q.N)))

    if edit.DONE.exists():
        data = edit.checked()
        direct = {s: b.checked(b.SMALL, s, b.DIRECT) for s in forms}
        for arm in edit.ARMS:
            summarize(
                arm, {s: edit.stage(arm, s).checked(b.DIRECT) for s in forms}, direct
            )
            for panel in (edit.r.VERIFY, edit.r.REPEAT):
                base = files.r.checked()[panel]["base"]
                delta = [a - c for a, c in zip(data[arm][panel], base, strict=True)]
                effects.append(
                    row(
                        arm,
                        panel,
                        f"{data[arm]['norm']:.5f}",
                        f"{sum(delta) / len(delta):.5f}",
                        sum(t > 0 for t in delta),
                        len(delta),
                    )
                )
    replay = []
    if live.DONE.exists():
        match = live.verified()
        summarize(
            "Live reserve",
            {s: live.trial(s).checked(b.LONG) for s in forms},
            {s: native.native(b.SMALL).checked(b.SMALL, s, b.LONG) for s in forms},
        )
        replay = [row(s, 288 - match[s][0], match[s][0]) for s in forms]
    if close.DONE.exists():
        closer = close.driver()
        closer.verified()
        summarize(
            "Close at 744",
            {s: closer.trial(s).checked(b.LONG) for s in forms},
            {s: native.native(b.SMALL).checked(b.SMALL, s, b.LONG) for s in forms},
        )
    return [
        "**Can the layer 18 signal guide a useful weight edit?** [Protocol](ACTIVATIONS.md#can-the-layer-18-signal-guide-a-useful-weight-edit).",
        "",
        '<a id="can-the-layer-18-signal-guide-a-useful-weight-edit"></a>',
        "",
        "The weight trials compare changed down-projection columns with the unmodified 3B direct model. Live reserve and Close at 744 are generation tests without weight changes. Both compare with the 3B native deliberation run. Close at 744 retains the generated context and supplies only a closing marker before the last 24 tokens. Positive margin changes favor the teacher’s choice. A replay match requires the same opening reply, stop flag and total generated tokens. Second turns are earned separately.",
        "",
        *table(
            "Edit/Set/Weight change norm/Mean margin change/Positive/Pairs", effects, 2
        ),
        *table("Live reserve form/Opening matches/Mismatches", replay, 1),
        *table(
            "Treatment/Forms/Calls/Tokens/Limit/Seconds/Right/Teacher right/Kept/Lost/Pairs/Teacher pairs/Kept/Lost",
            totals,
            1,
        ),
        *table("Compared with own baseline/Both/Gained/Lost/Net/Low/High", changes, 1),
        *table(
            "Treatment/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            breaks,
            3,
        ),
        *table(
            "Treatment/Forms/Skill/Right/Pairs/Extra/Versions at limit across forms",
            skills,
            3,
        ),
    ]
