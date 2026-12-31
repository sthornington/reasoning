"""Publish layer effects and independently checked decisions without prompt data."""

import math
from itertools import pairwise, permutations

import dense_batch_path_report as batch_path
import dense_breadth_report as breadth
import dense_card_joint_report as card_joint
import dense_card_layers_report as card_layers
import dense_card_numbers_report as card_numbers
import dense_card_report as card_union
import dense_count_rule_report as rule_target
import dense_finish_report as finish
import dense_finish_site_report as finish_site
import dense_finish_year as annual
import dense_five_rule_report as five
import dense_fork_report as fork
import dense_fork_sort_report as fork_sort
import dense_fresh_report as fresh
import dense_head_factor_report as factor
import dense_head_first_report as first_head
import dense_head_report as heads
import dense_history_report as history
import dense_history_year as history_year
import dense_logic_time_report as logic_time
import dense_number_boundary_report as boundaries
import dense_number_report as physical_numbers
import dense_offset_trial as t
import dense_offset_year as season
import dense_opening_choice as choice
import dense_opening_cross as opening_cross
import dense_opening_length as length_control
import dense_opening_report as opening
import dense_opening_rule as opening_rule
import dense_opening_scope as opening_scope
import dense_opening_small as smaller_start
import dense_operand_axis_report as axes
import dense_pair_budget as budget_pairs
import dense_parallel_report as parallel
import dense_parent_slot_report as parent_slot
import dense_partial_geometry as geometry
import dense_partial_report as partial
import dense_partial_span_report as span
import dense_path_vote as path_vote
import dense_quiet_report as quiet
import dense_request_order_report as request_order
import dense_rule_align_report as rule_align
import dense_rule_control_report as rule_control
import dense_rule_deadline_report as deadline
import dense_rule_fork_report as rule_fork
import dense_rule_reversal as reversal
import dense_rule_window_report as rule_window
import dense_scale_pairs as pairs
import dense_shield13_report as shield
import dense_source_cross_report as source_cross
import dense_source_report as source_swap
import dense_start_report as start_write
import dense_system_report as system_state
import dense_threshold_report as thresholds
import dense_tile_report as tiles
import dense_token_choice as token_choice
import dense_turn_broad_report as turn_broad
import dense_turn_pairs as turn_pairs
import dense_turn_report as turn
import dense_value_report as value
import dense_width_slot_report as width_slot
import dense_work_replay as work_replay
from followups import row
from width_study import read

cut, v, prior = t.cut, t.v, t.prior
m, h = cut.m, t.h


def measurements(probes, reference):
    n, ordered, both, calls, preference, contrast = m.metrics(probes)
    baseline = m.metrics(reference)
    return (
        n,
        ordered,
        both,
        calls,
        f"{preference:+.5f}",
        f"{preference - baseline[4]:+.5f}",
        f"{contrast:+.5f}",
        f"{contrast - baseline[5]:+.5f}",
    )


def intervals(probes):
    """YES needs offset > its NO lead. NO wins ties on the other question."""
    if m.NO >= m.YES:
        raise ValueError("Changed verdict tie break")
    return [(z[j + 1], z[j]) for z, _, _ in probes for j in range(0, 6, 2)]


def count(spans, shift):
    return sum(lo < shift <= hi for lo, hi in spans)


def optimum(spans):
    # Every nonempty intersection includes the minimum upper endpoint.
    # A midpoint just to its left also works and avoids fitting to exact ties.
    if not spans or not all(math.isfinite(z) for pair in spans for z in pair):
        raise ValueError("Missing or invalid verdict margins")
    ends = sorted({z for pair in spans for z in pair})
    candidates = [0.0, *((a + b) / 2 for a, b in pairwise(ends))]
    shift = max(candidates, key=lambda z: (count(spans, z), -abs(z), -z))
    best = count(spans, shift)
    if best != max(count(spans, hi) for _, hi in spans):
        raise ValueError("Interval bound disagrees with endpoint scan")
    return shift, best


def separate_fit(probes):
    spans = intervals(probes)
    return tuple(optimum(spans[j::3])[0] for j in range(3))


def assignments(probes, adjustments):
    if len(adjustments) != 3:
        raise ValueError("Missing context adjustment")
    spans = intervals(probes)
    return [
        sum(count(spans[j::3], shift) for j, shift in enumerate(order))
        for order in permutations(adjustments)
    ]


def bounds(probes, learned=None, separate=None):
    spans = intervals(probes)
    n, ordered, actual = m.metrics(probes)[:3]
    base = count(spans, 0.0)
    _, limit = optimum(spans)
    by_slot = sum(optimum(spans[j::3])[1] for j in range(3))
    if separate is not None and len(separate) != 3:
        raise ValueError("Missing context adjustment")
    if not actual <= base <= limit <= by_slot <= ordered <= n:
        raise ValueError("Inconsistent paired verdict ceiling")
    return (
        n,
        actual,
        base,
        "—" if learned is None else count(spans, learned),
        "—"
        if separate is None
        else sum(count(spans[j::3], delta) for j, delta in enumerate(separate)),
        limit,
        by_slot,
        ordered,
        n - ordered,
        ordered - limit,
    )


def ceilings(data, held):
    high, low = data["sites"]
    sources = {
        m.C: data["start"],
        m.L: data["end"],
        cut.CHOSEN: data["layers"][high],
        cut.WEAK: data["layers"][low],
    }
    fits = {key: optimum(intervals(probes))[0] for key, probes in sources.items()}
    contexts = {key: separate_fit(probes) for key, probes in sources.items()}
    checks = []
    rows = [
        row("Discovery", cut.BF, key, f"{fits[key]:+.6f}", *bounds(probes))
        for key, probes in sources.items()
    ]
    for layout, study in held.items():
        for fmt in cut.PRECISIONS:
            for key in (m.C, m.L, *cut.ARMS):
                shift = fits.get(key)
                if key in contexts:
                    shifts = contexts[key]
                    scores = assignments(study[fmt][key], shifts)
                    checks.append(
                        row(
                            layout,
                            fmt,
                            key,
                            *(f"{v:+.6f}" for v in shifts),
                            scores[0],
                            max(scores[1:]),
                            sum(v >= scores[0] for v in scores[1:]),
                        )
                    )
                rows.append(
                    row(
                        layout,
                        fmt,
                        key,
                        "—" if shift is None else f"{shift:+.6f}",
                        *bounds(study[fmt][key], shift, contexts.get(key)),
                    )
                )
    return [
        "### Could a single answer adjustment recover the decisions?",
        "",
        "This exploratory calculation holds every history and both verdict scores fixed. Add one constant to YES across all questions. A pair can succeed only if that constant exceeds the NO lead on the yes question and stays at or below the NO lead on the no question. NO wins exact ties by token order. We count how many of these intervals overlap. Actual counts both correct tokens leading the full vocabulary. All other scores compare only YES and NO, in exact arithmetic on the saved margins. They cannot establish independent tool use.",
        "",
        "Zero uses the original margins. Fit applies the adjustment chosen on the eight Conditional discovery batches to the six separate check batches, even for Local. Context fits three adjustments instead, one for each earlier action history. The histories cover two lookups, a catalog lookup alone and reading with the evidence supplied. We chose among zero and the midpoints between consecutive distinct thresholds, favoring the smallest absolute adjustment and then the lower one on a tie. Cycle and Reverse had no discovery measurements.",
        "",
        "Best uses an adjustment chosen after seeing the answers in that row. Three permits one per verdict position in each batch, shared across batches. Ordered permits a different adjustment per pair. These are optimistic diagnostic limits. Wrong order counts pairs no adjustment shared within the pair can fix. Conflict counts the minimum number of correctly ordered pairs lost when all must share one adjustment.",
        "",
        "| Layout | Precision | Scales | Adjustment | Pairs | Actual | Zero | Fit | Context | Best | Three | Ordered | Wrong order | Conflict |",
        "|---|---|---|" + "---:|" * 11,
        *rows,
        "",
        *(
            [
                "### Does it matter which context receives each adjustment?",
                "",
                "We assigned the same three discovery adjustments to the three histories in all six possible orders. Matched uses the intended assignment. Other best is the highest complete pair count among the five other assignments on those same 18 check pairs. Ties or better counts how many alternatives reached the matched score. The offsets appear in logit units. The two precisions reuse the same prompts.",
                "",
                "| Layout | Precision | Scales | Two lookups | Catalog | Reading | Matched | Other best | Ties or better |",
                "|---|---|---|" + "---:|" * 6,
                *checks,
                "",
            ]
            if checks
            else []
        ),
    ]


def discovery(data):
    high, low = data["sites"]
    start = data["start"]
    labels = {high: "chosen", low: "weak"}
    return [
        "### Which layer changes the preference for yes?",
        "",
        "The [layer experiment](ACTIVATIONS.md#where-does-the-transferred-preference-for-one-answer-enter-the-calculation) holds the Conditional layout fixed and starts with Conditional scales. On eight training batches with the right evidence and history supplied, we replace the output of one down projection at every prompt position. The replacement uses the same inputs with Local scales. All replaces the scales throughout the model. Each batch supplies three related verdict pairs and three pairs of stable commands.",
        "",
        "Preference averages YES minus NO logits across both questions. Discrimination is half the difference of those margins in the correct direction. Positive discrimination favors the right change of answer. Ordered counts positive differences. Both requires both correct tokens to lead the full vocabulary. Commands requires the correct leading token in both stable contexts. Shifts compare with Start. We selected the largest signed preference increase and the remaining layer closest to zero. Layer numbers start at zero.",
        "",
        "| Layer | Selection | Pairs | Ordered | Both | Commands | Preference | Shift | Discrimination | Shift |",
        "|---|---|" + "---:|" * 8,
        row("Start", "—", *measurements(start, start)),
        row("All", "—", *measurements(data["end"], start)),
        *(
            row(j, labels.get(j, "—"), *measurements(probes, start))
            for j, probes in enumerate(data["layers"])
        ),
        "",
    ]


def replication(held):
    rows, costs = [], []
    for k in m.f.CUTS:
        if not cut.marker(k).exists():
            continue
        record = cut.records(k, verify=True)
        held[k] = record["probes"]
        for fmt in cut.PRECISIONS:
            results = record["probes"][fmt]
            for arm in (m.C, m.L, *cut.ARMS):
                start = m.L if arm == cut.REVERSE else m.C
                rows.append(
                    row(k, fmt, arm, *measurements(results[arm], results[start]))
                )
        passed = cut.passed(record["probes"])
        for arm in cut.ARMS:
            info = record["files"][arm]
            costs.append(
                row(
                    k,
                    arm,
                    info["layer"],
                    f"{info['fields']:,}",
                    "yes" if passed else "no",
                )
            )
    if not rows:
        return []
    return [
        "### Does the preferred answer shift on held out histories?",
        "",
        "Each row uses six separate batches. Conditional and Local in the Scales column refer to all 26 layers. Chosen and Weak replace one projection with Local scales. Cycle rotates the differences among common groups within each output row of the chosen layer. Reverse starts with Local scales and restores Conditional scales at that layer. Shifts are relative to the starting scales for each change. FP32 repeats the calculation on the same decoded weights and histories.",
        "",
        "| Layout | Precision | Scales | Pairs | Ordered | Both | Commands | Preference | Shift | Discrimination | Shift |",
        "|---|---|---|" + "---:|" * 8,
        *rows,
        "",
        "Fields counts modified Q3_K scale fields relative to the starting file. All other bytes matched. Each file has 2,631,564,288 parameters and occupies 1,258,392,480 bytes. Reopening reproduced the BF16 intervention and removing the interventions restored the original outputs. The prediction is scored once per layout. At both precisions the full transfer must raise preference, the chosen increase must exceed both absolute controls and the reverse change must lower preference. Autonomous decisions are a separate test.",
        "",
        "| Layout | Swap | Layer | Fields | Layout passed preference test |",
        "|---|---|---:|---:|---|",
        *costs,
        "",
    ]


def matched(gold, current, a, b):
    ref = (a | b) & gold
    return (
        len(current),
        len(gold),
        len(gold & current),
        len(gold - current),
        len(current - gold),
        len(current & ref),
        len(ref - current),
        len((current & gold) - ref),
    )


def entries(k, mode, panel):
    for source in m.f.CUTS:
        arm = prior.e.OWN if source == k else prior.e.MOVED
        hits = prior.checked(prior.key(k, arm), mode, inputs=panel)
        yield source, prior.marker(k, arm, mode), hits
    for arm in t.study.ORDER:
        path = t.study.marker(k, arm, mode)
        if path.exists():
            hits = t.study.checked(t.study.key(k, arm), mode, inputs=panel)
            yield arm, path, hits


def changes(before, after):
    if before.keys() != after.keys():
        raise ValueError("Mismatched decision pairs")
    original = {key for key, z in before.items() if z == "both"}
    now = {key for key, z in after.items() if z == "both"}
    new = now - original
    return (
        len(now & original),
        len(original - now),
        len(new),
        sum(key[0].endswith(" A") for key in new),
        sum(key[0].endswith(" B") for key in new),
        sum(before[key] == "no" for key in new),
        sum(before[key] == "yes" for key in new),
    )


def transitions(trace, refs):
    rows, overlap = [], []
    for arm in cut.ARMS:
        for task, gold in refs.items():
            recovered = []
            for k in m.f.CUTS:
                if (k, arm) not in trace:
                    continue
                start = trace[k, cut.source(arm)][task]
                end = trace[k, arm][task]
                rows.append(row(k, arm, task, *changes(start, end)))
                recovered.append(
                    {key for key in gold if end[key] == "both" and start[key] != "both"}
                )
            if len(recovered) == 2:
                a, b = recovered
                overlap.append(row(arm, task, len(a), len(b), len(a & b), len(a | b)))
    return [
        "### Which opposite decisions changed after the swap?",
        "",
        "Each pair needs the required actions, citations and both correct verdicts. Kept, Lost and New compare with Conditional scales on the same layout, except that Reverse starts from Local scales. A and B split new successes by draw. The final columns count new successes where both original searches or readings already had valid evidence and citations but the model gave the same verdict twice.",
        "",
        "| Layout | Swap | Task | Kept | Lost | New | A | B | Both no before | Both yes before |",
        "|---|---|---|" + "---:|" * 7,
        *rows,
        "",
        *(
            [
                "Among the new successes the teacher also solved, how many did both layouts gain?",
                "",
                "| Swap | Task | Conditional | Local | Shared | Union |",
                "|---|---|" + "---:|" * 4,
                *overlap,
                "",
            ]
            if overlap
            else []
        ),
    ]


def deployment(mode, teachers):
    active = [k for k in m.f.CUTS if t.study.marker(k, cut.CHOSEN, mode).exists()]
    if not active:
        return []
    tool = mode == v.TOOLS
    panel = None if tool else h.dataset()
    gold = teachers()[1] if tool else h.checked(h.TEACHER, panel)
    if tool:
        catalog = read(pairs.g.h.x.h.SNAPSHOT)
        paired = {task: pairs.keys(task, catalog) for task in pairs.TESTS}
        skills = tuple(pairs.TESTS)
    else:
        skills = ("unaided", *h.UNAIDED, "evidence", "games")
    rows, costs, trace = [], [], {}
    for k in active:
        data = list(entries(k, mode, panel))
        refs = [x for _, _, x in data[:2]]
        for arm, path, scores in data:
            if tool and arm in (*m.f.CUTS, *cut.ARMS):
                trace[k, arm] = pairs.reconcile(path, catalog, paired, scores)
            for task in skills:
                sets = [s[task] for s in (gold, scores, *refs)]
                rows.append(row(k, arm, task, *matched(*sets)))
                if tool:
                    complete = [pairs.paired(paired[task], s) for s in sets]
                    rows.append(row(k, arm, task + " pairs", *matched(*complete)))
            doc = read(path)
            info = doc["data"] if tool else doc
            seconds = (
                sum(info[stage]["seconds"] for stage in ("first", "second"))
                if tool
                else sum(dt for dt, _ in info["calls"])
            )
            costs.append(
                row(k, arm, f"{sum(info['buffers'].values()):,.2f}", f"{seconds:.2f}")
            )
    return [
        "### Did the layer swap help independent tool decisions?"
        if tool
        else "### Did the layer swap preserve independent reasoning?",
        "",
        "The two starting files for each layout differ in the source of the scale changes. Kept, Missed and Extra compare with the 120B teacher. Reference successes are teacher wins solved by either starting file. Preserved and Lost count those same cases, and New counts teacher successes neither starting file solved. Reopen runs must exactly replay the corresponding starting model.",
        "",
        "Students have 24 tokens per action. The teacher has up to 768. The 192 searches and 48 readings form 96 and 24 pairs requiring opposite decisions based on the same evidence."
        if tool
        else "Each model has 768 tokens per turn. Unaided covers 96 pairs across six skills. Evidence covers 16 pairs and games covers 24 interactive trials.",
        "",
        "| Layout | Scales | Test | Solved | Teacher | Kept | Missed | Extra | Preserved | Lost | New |",
        "|---|---|---|" + "---:|" * 8,
        *rows,
        "",
        "Runtime buffers and generation time for one run on this panel follow.",
        "",
        "| Layout | Scales | MiB | Seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
        *(
            transitions(trace, {s: pairs.paired(paired[s], gold[s]) for s in skills})
            if tool
            else []
        ),
    ]


def common(scores, task):
    hits = scores["Both " + task]
    if hits != scores["Familiar " + task] & scores["Reworded " + task]:
        raise ValueError("Inconsistent cross-wording successes")
    return hits


def conservation(scores, teacher, choice, controls):
    def keep(variant):
        return common(teacher, "Paired search") & common(
            scores[variant], "Paired search"
        )

    current = keep(choice)
    start = scores[season.START]
    losses = [
        len(
            (common(start, task) & common(teacher, task)) - common(scores[choice], task)
        )
        for task in ("Search", "Read")
    ]
    others = [len(keep(arm)) for arm in (season.START, *controls)]
    return (
        len(current),
        *others,
        *losses,
        len(current) > max(others) and not any(losses),
    )


def year_report(study=season):
    y = season.y
    adapter = study is history_year
    choice, *controls = history.f.ARMS if adapter else (cut.CHOSEN, cut.WEAK, cut.CYCLE)
    if not any(
        study.marker(k, choice if adapter else study.START).exists() for k in m.f.CUTS
    ):
        return []
    wide = y.t.checked(y.PARENT, y.MODE)
    raw = y.season.checked("teacher")[0]["teacher"]
    teacher = {key: s for key, (_, s) in y.t.search.year.other.categories(raw).items()}
    rows, costs, overlap, comparisons, gates, swaps = [], [], [], [], [], []
    hits = {}
    for arm in study.ORDER:
        for k in m.f.CUTS:
            file = study.marker(k, arm)
            if not file.exists():
                continue
            scores = study.checked(study.key(k, arm), study.MODE)
            hits[k, arm] = scores
            for task in y.TASKS:
                gold, before, now = (
                    common(d, task) for d in (teacher, hits[k, season.START], scores)
                )
                rows.append(
                    row(
                        k,
                        arm,
                        task,
                        len(scores["Familiar " + task]),
                        len(scores["Reworded " + task]),
                        len(now),
                        len(common(wide, task)),
                        len(gold),
                        len(gold & now),
                        len(gold - now),
                        len(now - gold),
                        len(gold & (now - before)),
                        len(gold & (before - now)),
                    )
                )
            if arm in controls:
                for task in y.TASKS:
                    chosen = common(hits[k, choice], task)
                    control, gold = common(scores, task), common(teacher, task)
                    comparisons.append(
                        row(
                            k,
                            arm,
                            task,
                            len(chosen - control),
                            len(control - chosen),
                            len(gold & (chosen - control)),
                            len(gold & (control - chosen)),
                        )
                    )
            info = read(file)["data"]
            seconds = sum(info[j]["seconds"] for j in ("first", "second"))
            costs.append(
                row(k, arm, f"{sum(info['buffers'].values()):,.2f}", f"{seconds:.2f}")
            )
        if all((k, arm) in hits for k in m.f.CUTS):
            task = "Paired search"
            a, b = (common(hits[k, arm], task) for k in m.f.CUTS)
            gold = common(teacher, task)
            overlap.append(
                row(arm, len(a), len(b), len(a & b), len(a | b), len(a & b & gold))
            )
    for k in m.f.CUTS:
        if adapter and (k, choice) in hits:
            prior = season.checked(season.key(k, cut.CHOSEN), season.MODE)
            for task in y.TASKS:
                start = common(hits[k, season.START], task)
                layer = common(prior, task) - start
                fitted = common(hits[k, choice], task) - start
                gold = common(teacher, task)
                swaps.append(
                    row(
                        k,
                        task,
                        len(layer),
                        len(fitted),
                        len(layer & fitted),
                        len(layer & fitted & gold),
                        len((fitted - layer) & gold),
                    )
                )
        if all((k, arm) in hits for arm in study.ORDER):
            scores = {arm: hits[k, arm] for arm in study.ORDER}
            if scores[season.START] != scores[study.ORDER[-1]]:
                raise ValueError("Reopened deployment changed the scores")
            *counts, passed = conservation(scores, teacher, choice, controls)
            gates.append(row(k, *counts, "yes" if passed else "no"))
    return [
        "### Does the rank two edit transfer to another year?"
        if adapter
        else "### Does the layer swap transfer to another year?",
        "",
        "The [history transfer test](ACTIVATIONS.md#does-removing-the-history-effect-work-on-another-year) reuses the starting files and another year's records from the layer swap study. The chosen edit is Remove. Add and Cycle are its controls. We reloaded each adapter without refitting. All models get 24 tokens per action. Each wording has 120 searches, 60 opposite search pairs and 24 readings. Reopen must match every starting action."
        if adapter
        else "The [separate year](ACTIVATIONS.md#does-the-layer-25-transfer-survive-different-records-and-wording) has different records and was used in earlier studies. Each model including the teacher gets 24 tokens per action. Each wording tests 120 searches, 60 opposite search pairs and 24 readings. The starting file uses Conditional scales on each layout. Reopen requires exact replay.",
        "",
        "Both requires success in both wordings. Wider and Teacher show reference counts under the same rule. Kept, Missed and Extra compare to the teacher. Gained and Lost count teacher successes gained or lost against Start.",
        "",
        "| Layout | Edit | Test | Familiar | Reworded | Both | Wider | Teacher | Kept | Missed | Extra | Gained | Lost |"
        if adapter
        else "| Layout | Swap | Test | Familiar | Reworded | Both | Wider | Teacher | Kept | Missed | Extra | Gained | Lost |",
        "|---|---|---|" + "---:|" * 10,
        *rows,
        "",
        *(
            [
                "The overlap counts complete search pairs solved under both wordings by both layouts. Teacher shared also requires the teacher to solve the pair.",
                "",
                "| Edit | Conditional | Local | Shared | Union | Teacher shared |"
                if adapter
                else "| Swap | Conditional | Local | Shared | Union | Teacher shared |",
                "|---|" + "---:|" * 5,
                *overlap,
                "",
            ]
            if overlap
            else []
        ),
        *(
            [
                "These comparisons count cases solved in both wordings by just one of the chosen edit and its control. The last two columns restrict these differences to cases the teacher solved.",
                "",
                "| Layout | Control | Task | Chosen only | Control only | Teacher and chosen only | Teacher and control only |",
                "|---|---|---|" + "---:|" * 4,
                *comparisons,
                "",
            ]
            if comparisons
            else []
        ),
        *(
            [
                "These are gains over the same starting file in both wordings. Shared counts gains under both interventions. Shared with teacher also requires the teacher to solve them. Unique with teacher counts gains shared by the teacher and Remove but absent after the scale swap.",
                "",
                "| Layout | Test | Layer 25 | Remove | Shared | Shared with teacher | Unique with teacher |",
                "|---|---|" + "---:|" * 5,
                *swaps,
                "",
            ]
            if swaps
            else []
        ),
        *(
            [
                "After exact reopening, the chosen edit must retain more teacher pairs under both wordings than Start and each control. It must lose zero individual search or reading cases that Start and the teacher both solved under both wordings.",
                "",
                f"| Layout | {choice} | Start | {controls[0]} | {controls[1]} | Lost searches | Lost readings | Passed |",
                "|---|" + "---:|" * 6 + "---|",
                *gates,
                "",
            ]
            if gates
            else []
        ),
        "Seconds sum generation time for both wordings.",
        "",
        "| Layout | Edit | MiB | Seconds |"
        if adapter
        else "| Layout | Swap | MiB | Seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]


def report(teachers):
    if not m.DONE.exists():
        return []
    data, held = m.records(), {}
    return [
        *discovery(data),
        *replication(held),
        *ceilings(data, held),
        *deployment(v.TOOLS, teachers),
        *deployment(v.THINK, teachers),
        *history.report(teachers),
        *year_report(),
        *year_report(history_year),
        *thresholds.report(),
        *tiles.report(teachers),
        *quiet.report(teachers),
        *finish.report(teachers),
        *annual.report(),
        *shield.report(teachers),
        *logic_time.report(),
        *request_order.report(),
        *batch_path.report(),
        *parallel.report(),
        *path_vote.report(),
        *fresh.report(),
        *system_state.report(),
        *partial.report(),
        *span.report(),
        *geometry.report(),
        *breadth.report(teachers),
        *smaller_start.report(),
        *fork.report(),
        *opening.report(),
        *length_control.report(),
        *finish_site.report(),
        *value.report(),
        *heads.report(),
        *token_choice.report(),
        *first_head.report(),
        *rule_target.report(),
        *opening_rule.report(),
        *start_write.report(),
        *deadline.report(),
        *turn.report(),
        *reversal.report(),
        *turn_broad.report(teachers),
        *turn_pairs.report(),
        *choice.report(),
        *work_replay.report(),
        *rule_fork.report(),
        *fork_sort.report(teachers),
        *source_swap.report(teachers),
        *source_cross.report(teachers),
        *card_layers.report(),
        *card_union.report(teachers),
        *card_joint.report(),
        *card_numbers.report(),
        *physical_numbers.report(teachers),
        *boundaries.report(),
        *axes.report(),
        *budget_pairs.report(),
        *five.report(),
        *parent_slot.report(teachers),
        *opening_scope.report(),
        *opening_cross.report(),
        *width_slot.report(teachers),
        *rule_control.report(),
        *rule_align.report(),
        *rule_window.report(),
        *factor.report(),
    ]
