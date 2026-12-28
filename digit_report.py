"""Aggregate digit classifiers and deployment interventions without exposing examples."""

import digit_edit as e
import digit_read as f
from followups import row


def totals(blocks):
    return [sum(v) for v in zip(*blocks, strict=True)]


def table(result):
    lines = [
        "## Can the students identify a digit from their own activations?",
        "",
        "The [single-question readout](ACTIVATIONS.md#can-the-model-recover-a-digit-without-a-matching-donor) fits a separate ten-way linear classifier at each position and layer. All fits use 400 training questions. Each of the two test depths contributes 100 subtraction and 100 addition questions. The input and target digits occur together exactly once in each block of 100. Random guessing averages 40 of 400. The classifiers see one question at a time and have no access to the last answer digit.",
        "",
        "Question stops at the prompt. Work includes the reference calculation but no answer. Prefix adds all earlier digits of the answer. The ordinary model prediction uses this same prefix and the entire vocabulary. The earlier swap [chose its signal using the answer](reports/cognition.md#can-the-same-answer-signal-move-between-unrelated-problems). Its questions differ from these.",
        "",
        "| Student | Readout | Subtract 4 /100 | Add 4 /100 | Subtract 6 /100 | Add 6 /100 | Total /400 | Both /200 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    widths = (("wide", "2.69B"), ("small", "1.71B"))
    for key, name in widths:
        data = result[key]
        records = {"Model, prefix": data["natural"]}
        for i in (20, 21):
            for pos in f.POSITIONS:
                records[f"Layer {i}, {pos}"] = data["layers"][i][pos]["answer"]
        for label, values in records.items():
            lines.append(row(name, label, *(v[0] for v in values), *totals(values)))
    lines += [
        "",
        "### What can a linear classifier recover at each layer?",
        "",
        "The three numbers per cell count correct predictions of the final operand digit, the final answer digit and the final answer digit with training labels shuffled. Each number is out of 400. The layer numbers start at zero. Looking across all layers is exploratory. The probes on the inputs to the down projections show which representations a fitted classifier can use.",
        "",
        "| Layer | 2.69B question | 2.69B work | 2.69B prefix | 1.71B question | 1.71B work | 1.71B prefix |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i in range(f.r.N):
        cells = []
        for key, _ in widths:
            for pos in f.POSITIONS:
                values = result[key]["layers"][i][pos]
                cells.append(
                    " / ".join(
                        str(totals(values[k])[0])
                        for k in ("input", "answer", "shuffled")
                    )
                )
        lines.append(row(i, *cells))
    return [*lines, ""]


def interventions(data):
    lines = [
        "## Can the four layers use an answer signal learned from training alone?",
        "",
        "The [fixed-size weight edits](ACTIVATIONS.md#can-a-fixed-size-edit-use-the-models-own-prediction) fit one average response per answer digit from separate 2.69B calibration examples. The offset control shifts the digit by five modulo ten. The opposite control negates the change. The 1.71B student receives the known calculation and earlier digits. It must predict the last digit from its own activations. No paired examples or wider model are available at test time.",
        "",
        "Last applies the new weights only at the final position. All applies them to every position and checks the answer after export and reload. Both requires the correct last digit on each member of a pair. Each file keeps the original adapter size. The [standalone reasoning and game tests](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) and [tool tests](reports/cognition.md#did-calculation-training-preserve-tool-decisions-at-24-tokens) assess the exported versions.",
        "",
        "| File | Positions | Subtract 4 /100 | Add 4 /100 | Subtract 6 /100 | Add 6 /100 | Total /400 | Both /200 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def entry(name, scope, vals):
        return row(name, scope, *(v[0] for v in vals), *totals(vals))

    lines.append(entry("1.71B trained steps", "Unedited", data["parent"]))
    for k, name in e.FILES.items():
        for scope in ("last", "all"):
            lines.append(entry(name, scope.title(), data["edits"][k][scope]))
    return [*lines, ""]


def report():
    import digit_center
    import digit_change
    import digit_export
    import digit_geometry
    import digit_parts
    import digit_rank
    import digit_sort
    import digit_stage
    import digit_truncated
    import digit_unaided

    if not f.DONE.exists():
        return []
    lines = table(f.checked())
    if e.DONE.exists():
        lines += interventions(e.checked())
        lines += (
            completion() + crossing() + review() + digit_change.report() + alignment()
        )
        lines += digit_export.report() + digit_unaided.report()
        lines += digit_geometry.report() + digit_center.report() + digit_sort.report()
        lines += digit_parts.report() + digit_truncated.report()
        lines += digit_rank.report() + digit_stage.report()
    return lines


def completion():
    import digit_completion as c

    details = {k: c.details(k) for k in c.ARMS if c.marker(k).exists()}
    scores = {k: value[0] for k, value in details.items()}
    trajectories = []
    if "small" not in scores:
        return []
    by_task = []
    lengths = [len(c.split(r, "whole")[1]) - 1 for r in c.cached()]
    groups = [
        {j for j, n in enumerate(lengths) if j // 100 % 2 == kind and n == digits}
        for kind, digits in ((0, 2), (0, 3), (1, 2))
    ]
    if list(map(len, groups)) != [28, 172, 200]:
        raise ValueError("Unexpected target lengths")
    lines = [
        "## How far can we remove the answer prefix in the standalone runtime?",
        "",
        "On the [same 400 fresh questions](ACTIVATIONS.md#does-the-digit-edit-help-complete-the-same-answers), the model receives the worked calculation. Withhold the last digit, the last two digits or the whole answer. The last two tests coincide on two-digit answers. Each run gives the exported file eight tokens. Next counts correct first predictions and Exact requires the entire missing suffix and end token. Both requires both replies of the pair to be exact. Lost and Added compare exact replies with the unedited 1.71B student. Length counts wrong lengths or unfinished replies.",
        "",
        "| File | Withheld | Next /400 | Exact /400 | Both /200 | Lost | Added | Length |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in scores.items():
        name = {
            "wide": "2.69B trained steps",
            "small": "1.71B trained steps",
            **e.FILES,
            **c.sc.route.hybrid.FILES,
        }[k]
        trajectories.append(row(name, *details[k][1]))
        first, correct, _, _ = v["whole"]
        by_task.append(
            row(
                name,
                *(f"{len(first & group)} / {len(correct & group)}" for group in groups),
            )
        )
        for mode, (first, exact, pairs, wrong) in v.items():
            base = scores["small"][mode][1]
            lines.append(
                row(
                    name,
                    mode,
                    len(first),
                    len(exact),
                    len(pairs),
                    len(base - exact),
                    len(exact - base),
                    wrong,
                )
            )
    return [
        *lines,
        "",
        "### Did generation reach the right final position?",
        "",
        "When generating the full number, Prefix counts replies that reached the last digit with the correct preceding digits. Through also requires the correct final digit. Exact requires the end token too. Missed prefix counts cases where the model predicted the last digit given the correct prefix but failed to generate that prefix itself. Repeat counts identical token sequences on the 228 two-digit questions that received the same input twice.",
        "",
        "| File | Prefix /400 | Through /400 | Exact /400 | Missed prefix /400 | Repeat /228 |",
        "|---|---:|---:|---:|---:|---:|",
        *trajectories,
        "",
        "### Is the first digit or the rest of the number wrong?",
        "",
        "Each cell gives correct first digits followed by exact complete replies when no answer digit was supplied. All rows receive the calculation. Grouping by the correct answer length is diagnostic. The generator does not receive the target length. Only subtraction includes three-digit answers, so overall differences by operation mix length and task.",
        "",
        "| File | Subtract two digits /28 | Subtract three digits /172 | Add two digits /200 |",
        "|---|---:|---:|---:|",
        *by_task,
        "",
    ]


def crossing(repeat=False):
    import digit_cross as c

    if not (c.REPEAT if repeat else c.DONE).exists():
        return []
    data = c.checked(repeat)
    lines = [
        "## Is the layer 21 change in the incoming state or the weights?",
        "",
        "The [layer comparison](ACTIVATIONS.md#does-layer-21-need-wider-weights-or-a-better-input) reuses training examples and tests 400 new questions. The complete reference calculation and earlier answer digits are available. Full permits the whole vocabulary and Digits restricts the same logits to ten digits. Other counts unrestricted predictions outside that set. The wider block replacements are temporary weight changes at all positions. They add parameters and use the smaller model's own activations.",
        "",
        "| Model | Full /400 | Both /200 | Digits /400 | Both /200 | Other |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "wide": "2.69B trained steps",
        "small": "1.71B trained steps",
        **e.FILES,
        **{str(i): f"Wider block {i}" for i in c.SITES},
    }
    for k, name in names.items():
        scores = data["scores"][k]
        lines.append(
            row(
                name,
                *totals(scores["full"]),
                *totals(scores["digits"]),
                scores["nondigits"],
            )
        )
    lines += [
        "",
        "### What happens when we cross the state and the block?",
        "",
        "N uses the 1.71B student and W uses the 2.69B student. The first letter supplies the input to the feed-forward block and the second its weights, including the adapter. The four probe columns count correct final digits from separate linear classifiers. The last two columns count actual next-token decisions in the smaller model after replacing just the final position's block output. Each intervention uses the same question at the same position. The original residual stream stays in place.",
        "",
        "| Layer | Source | Input /400 | Gate /400 | Up /400 | Product /400 | Actual /400 | Both /200 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i in c.SITES:
        for key in c.CELLS:
            rec = data["sites"][str(i)][key]
            lines.append(
                row(
                    i,
                    key,
                    *(totals(rec["probes"][kind])[0] for kind in c.STAGES),
                    *totals(rec["model"]["full"]),
                )
            )
    lines += [
        "",
        "### How much does the input change the effect of wider weights?",
        "",
        "Each count measures the change in correct last digits out of 400 when the wider weights replace the smaller ones at the final position. The interaction subtracts the first change from the second. Its size depends on the accuracy scale.",
        "",
        "| Layer | With smaller input | With wider input | Interaction |",
        "|---|---:|---:|---:|",
    ]
    for i in c.SITES:
        rec = data["sites"][str(i)]
        nn, nw, wn, ww = [totals(rec[k]["model"]["full"])[0] for k in c.CELLS]
        lines.append(row(i, nw - nn, ww - wn, ww - wn - nw + nn))
    if repeat:
        lines[0] = "## Does the interaction repeat on new questions?"
        lines[2] = (
            "The [repeat](ACTIVATIONS.md#do-the-layer-21-interactions-repeat) keeps the same models, training cases and intervention sites. It shares 400 new questions with the repeat of the input correction. Each question still comes with the reference calculation and earlier answer digits."
        )
        headings = {
            "### What happens when we cross the state and the block?": "### What happens when we cross them again?",
            "### How much does the input change the effect of wider weights?": "### How large is the interaction on the repeat?",
        }
        lines = [headings.get(line, line) for line in lines]
        return [*lines, ""]
    return [*lines, "", *crossing(True)]


def review():
    import digit_review as v

    if not v.DONE.exists():
        return []
    import digit_teacher

    records = [("First", *v.checked())]
    if v.REPEAT.exists():
        records.append(("Repeat", *v.checked(True)))
    lines = [
        "## Can a second pass review the last digit of the student's own answer?",
        "",
        "This [exploratory follow-up](ACTIVATIONS.md#can-the-student-review-its-own-last-digit) reuses 400 questions from the prefix test in the first set. Repeat uses a separate seed with the same review rule and no tuning. Provided supplies only the calculation. Unaided starts at the question. Neither supplies any digits of the answer. The unedited student writes the draft. Both reviewers receive the same draft through its penultimate digit and can replace only its last digit. Lost and Added compare against the draft. Time includes the draft and the indicated review calls. It excludes loading or switching adapters.",
        "",
        "The edited reviewer adds a second 2,133,696-byte adapter. The base and both adapters together occupy 1,068,030,240 bytes. The experiment runs the two adapters in sequence.",
        "",
        "| Set | Input | Reviewer | Eligible | Changed | Correct /400 | Both /200 | Lost | Added | Seconds |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, stats, raw in records:
        for mode in v.CONDITIONS:
            base = stats[mode]["draft"][0]
            for arm, name in (
                ("draft", "None"),
                ("small", "Original"),
                ("units-real", "Edited"),
            ):
                correct, pairs, changed = stats[mode][arm]
                seconds = raw[mode]["draft_seconds"] + (
                    0 if arm == "draft" else raw[mode][arm]["seconds"]
                )
                lines.append(
                    row(
                        label,
                        mode,
                        name,
                        len(raw[mode]["eligible"]),
                        len(changed),
                        len(correct),
                        len(pairs),
                        len(base - correct),
                        len(correct - base),
                        f"{seconds:.1f}",
                    )
                )
    lines += [
        "",
        "### How do the review results differ by operation?",
        "",
        "Each operation has 200 questions, each with a changed partner. The first two counts give exact draft and edited answers. Pair losses and gains count groups of two relative to the draft, keeping the same pair identities. The second set uses fresh examples from the same templates and model files.",
        "",
        "| Set | Input | Operation | Draft /200 | Edited /200 | Draft pairs /100 | Edited pairs /100 | Pairs lost | Pairs gained |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, stats, _ in records:
        for mode in v.CONDITIONS:
            for index, operation in enumerate(("Subtract", "Add")):
                a, b, _ = stats[mode]["draft"]
                x, y, _ = stats[mode]["units-real"]
                questions = {i for i in range(400) if i // 100 % 2 == index}
                pairs = {i // 2 for i in questions}
                lines.append(
                    row(
                        label,
                        mode,
                        operation,
                        len(a & questions),
                        len(x & questions),
                        len(b & pairs),
                        len(y & pairs),
                        len((b - y) & pairs),
                        len((y - b) & pairs),
                    )
                )
    if digit_teacher.DONE.exists():
        lines += [
            "",
            "### Which unaided teacher answers did the two-pass system preserve?",
            "",
            "The 120B teacher receives the same bare questions and up to 768 tokens. The student has the same draft budget and up to two extra tokens on eligible reviews. Neither receives tools or a worked calculation. The original and edited reviewers both start from the same draft. Losses count teacher successes missed. Additions count successful replies unique to the student.",
            "",
            "| Set | Student | Teacher /400 | Teacher pairs /200 | Lost | Added | Pairs lost | Pairs added |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for (label, stats, _), (hits, pairs) in zip(
            records, digit_teacher.checked(), strict=True
        ):
            for arm, name in (
                ("draft", "Draft"),
                ("small", "Original"),
                ("units-real", "Edited"),
            ):
                correct, both, _ = stats["unaided"][arm]
                lines.append(
                    row(
                        label,
                        name,
                        len(hits),
                        len(pairs),
                        len(hits - correct),
                        len(correct - hits),
                        len(pairs - both),
                        len(both - pairs),
                    )
                )
    return [*lines, ""]


def alignment(repeat=False, *, data=None):
    import digit_align as a

    if not (a.REPEAT if repeat else a.DONE).exists():
        return []
    if data is None:
        data = a.checked(repeat)
    lines = [
        "## Can a fitted change to the incoming state replace the wider input?",
        "",
        "This [weight test](ACTIVATIONS.md#can-we-learn-the-wider-input-at-layer-21) changes the gate and up matrices in layer 21, then runs all positions with the small model's own activations. The training examples are shared with the earlier probes. The 400 test questions are new. Each includes the calculation and earlier digits. Restoring one wider block adds 37,781,504 parameters including its adapter. These scores use the weights in memory.",
        "",
        "State error divides the distance to the wider incoming state by its original value over all 400 cases. The same change to the input is used for both widths. A value below one means a closer match. Accuracy counts actual unrestricted last digits. The last column counts correct predictions if the model can only choose a digit.",
        "",
        "| Block width | Fit | State error | Correct /400 | Both /200 | Digits /400 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k, label in (("small", "2,048"), ("wide", "6,144")):
        for arm in a.ARMS:
            result = data[k][arm]
            error = 1.0 if arm == "unaltered" else data["error"][arm]
            lines.append(
                row(
                    label,
                    arm,
                    f"{error:.3f}",
                    *totals(result["full"]),
                    totals(result["digits"])[0],
                )
            )
    narrow, wide = (
        totals(data[k]["matched"]["full"])[0] - totals(data[k]["unaltered"]["full"])[0]
        for k in ("small", "wide")
    )
    lines += [
        "",
        f"The correction changed the narrow block's score by {narrow:+d} and the wide block's score by {wide:+d}. The interaction was {wide - narrow:+d} correct digits on the accuracy scale.",
        "",
    ]
    if repeat:
        lines[0] = "## Does the fitted input correction repeat on new questions?"
        lines[2] = (
            "The [repeat](ACTIVATIONS.md#do-the-layer-21-interactions-repeat) uses 400 new questions, the original calibration data and the same layer, width choices, correction and shuffled control. Each example still includes the calculation and earlier answer digits."
        )
        return lines
    if not a.REPEAT.exists():
        return lines
    second = a.checked(True)
    return lines + alignment(True, data=second) + alignment_groups(data, second)


def alignment_gain(block, reference, metric):
    return [
        a[metric] - b[metric]
        for a, b in zip(block["matched"]["full"], block[reference]["full"], strict=True)
    ]


def width_effect(data, reference, metric):
    narrow, wide = (
        alignment_gain(data[k], reference, metric) for k in ("small", "wide")
    )
    return [w - n for n, w in zip(narrow, wide, strict=True)]


def alignment_groups(first, repeat):
    lines = [
        "### Does the width advantage repeat for both operations and lengths?",
        "",
        "This breakdown uses the same two panels and the same fitted correction. Narrow and Wide give the change in correct last digits after fitting, relative to the unaltered block at each width. The interaction subtracts the narrow gain from the wide gain. Pairs applies that subtraction to the number of two-question pairs solved in full. The last column uses a shuffled fit in place of the unaltered block as the reference for both widths. The supplied work and earlier digits are identical within a question.",
        "",
        "| Set | Operation | Depth | Narrow /100 | Wide /100 | Interaction /100 | Pairs /50 | Interaction vs shuffled /100 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    cells = [
        (operation, depth)
        for depth in f.DEPTHS[2:]
        for operation in ("Subtract", "Add")
    ]
    for name, data in (("First", first), ("Repeat", repeat)):
        for (op, depth), n, w, paired, shuffle in zip(
            cells,
            alignment_gain(data["small"], "unaltered", 0),
            alignment_gain(data["wide"], "unaltered", 0),
            width_effect(data, "unaltered", 1),
            width_effect(data, "shuffled", 0),
            strict=True,
        ):
            lines.append(
                row(
                    name,
                    op,
                    depth,
                    *(f"{v:+d}" for v in (n, w, w - n, paired, shuffle)),
                )
            )
    return [*lines, ""]
