"""Separate local residual fit, deployed token agreement and completed decisions."""

import rule_card_fresh as fresh
import rule_restore_center as screen
import rule_restore_check as replication
import rule_restore_choice as choice
from followups import row
from width_study import read

live = fresh.live
replay = live.restore
fit = replay.fit
t = live.t
parts = replay.parts
pair = replay.pair


def diagnostics(k):
    cfg = replay.trace.checked(k)
    files = fit.checked(k + "-phase")
    scored = replay.checked(k)
    base = live.w.trace.inventory(k)[k]
    for mode in ("base", *fit.MODES):
        edit = files.get(k + "-" + mode)
        key = k if not edit else k + "-" + mode
        values = edit["residual"] if edit else dict.fromkeys(fit.PHASES, 1)
        hits, cost, first, second = scored[mode]
        yield row(
            key,
            cfg["missing"],
            *(f"{values[p]:.3f}" for p in fit.PHASES),
            hits,
            *(f"{v:.3f}" for v in (cost, first, second)),
            f"{base['parameters'] + (edit['parameters'] if edit else 0):,}",
            f"{base['bytes'] + (edit['bytes'] if edit else 0):,}",
        )


def panel(task, scores):
    import rule_joint_report as r

    if task == "year":
        values = live.year.other.categories(scores)
        keys = ("Both Search", "Both Read")
    else:
        values = r.categories(task, scores)
        keys = ("All searches", "All readings") if task == "direct" else tuple(values)
    return {k: values[k] for k in keys}


def measure(k, mode, task):
    name = k + "-" + mode
    if mode == "base":
        files = live.w.trace.inventory(k)
        if task != "year":
            scores, (seconds, buffers) = t.checked(k, task, files)
            return scores, seconds, sum(buffers.values())
        scores = live.year.checked(k, files)
        data = read(live.year.marker(k))["data"]
    elif task == "fresh":
        scores = fresh.checked(name)
        return scores, scores["seconds"], scores["buffers"]
    else:
        scores, data = live.checked(name, task)
    seconds = sum(data[p]["seconds"] for p in ("first", "second"))
    return scores, seconds, sum(data["buffers"].values())


def outcomes(ready):
    import rule_joint_report as joint
    import rule_span_report as span

    behavior, costs, versus = [], [], []
    openings, stages = [], []
    for task in (*live.PANELS, "fresh"):
        target = None
        for k in ready:

            def available(m, owner=k, test=task):
                name = owner + "-" + m
                file = (
                    fresh.marker(name) if test == "fresh" else live.marker(name, test)
                )
                return file.exists()

            modes = [m for m in fit.MODES if available(m)]
            if task == "fresh" and k in choice.ARMS:
                modes.extend(m for m in choice.MODES if available(m))
            if not modes:
                continue
            if target is None:
                teacher = (
                    live.season.checked("teacher")[0]["teacher"]
                    if task == "year"
                    else t.b.teacher(task)
                )
                target = panel(task, teacher)
            if task != "fresh" and available("back"):
                modes.append("back")
            if k in parts.LIVE:
                extra = (
                    ("both", "shared", "detail")
                    if task == "fresh"
                    else ("both", "clear", *parts.MODES, "reset")
                )
                modes.extend(m for m in extra if available(m))
            reference = None
            for m in ("base", *modes):
                key = k if m == "base" else k + "-" + m
                scores, seconds, buffers = measure(k, m, task)
                values = panel(task, scores)
                if task == "direct":
                    path = t.marker(k, task) if m == "base" else live.marker(key, task)
                    records = read(path)["data"]
                    openings.append(joint.opening(key, records))
                    stages.append(row(key, *span.errors(records, scores)))
                costs.append(row(task, key, f"{seconds:.2f}", f"{buffers:,.2f}"))
                if m == "base":
                    base = values
                if m == "phase":
                    reference = values
                for label, result in values.items():
                    if reference is not None and m in (
                        "both",
                        *parts.MODES,
                        *choice.MODES,
                    ):
                        versus.append(
                            row(
                                task,
                                key,
                                label,
                                *t.b.compare(target[label], reference[label], result),
                            )
                        )
                    behavior.append(
                        row(
                            task,
                            key,
                            label,
                            *t.b.compare(target[label], base[label], result),
                        )
                    )
    if not behavior:
        return []
    return [
        "### Did replacing the missing update restore complete decisions?",
        "",
        "Each reference is the same reduced model without an adapter. Back, Clear and Reset repeat the original after the initial fits, the paired fit and the decomposition respectively. Each requires exact action records. Direct combines the two panels of the first catalog. Year requires both wordings of a case. Fresh covers unaided reasoning pairs and games. A pair needs both answers correct. The final four columns count only successes of the 120B teacher. Gains and losses compare the same problems before and after each intervention. Only completed trials appear.",
        "",
        "| Task | File | Capability | Cases | Base | Solved | Gains | Losses | Teacher | Kept | Missed | Shared gains | Shared losses |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *behavior,
        "",
        *(
            [
                "The table below compares the interventions with Phase at the same block and deployment cost. The last two columns count gains and losses on teacher successes relative to Phase.",
                "",
                "| Task | File | Capability | Cases | Phase | Solved | Gains | Losses | Teacher | Kept | Missed | Shared gains | Shared losses |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *versus,
                "",
            ]
            if versus
            else []
        ),
        "On the first catalog, the 240 opening responses include requests on supplied readings. The next table follows only the searches that started with the required tool and argument. Next counts missing or incorrect second requests. Extra counts unnecessary requests after the correct sequence. Invalid end counts malformed or unfinished final answers. The final column counts tool use on the 48 supplied readings.",
        "",
        "| File | At limit | Invalid | Database | Web | Direct answer |",
        "|---|---:|---:|---:|---:|---:|",
        *openings,
        "",
        "| File | Correct start | Next | Extra | Invalid end | Bad citation | Wrong verdict | Complete | Reading calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stages,
        "",
        "Seconds cover the run’s engine calls. Buffer totals include model, cache, compute and any adapter on the GB10. These exclude process overhead and do not estimate peak resident memory. Early failures can shorten a run.",
        "",
        "| Task | File | Seconds | Buffers MiB |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]


def report():
    ready = [k for k in replay.trace.BASES if replay.marker(k).exists()]
    if not ready:
        return []
    return [
        "### How much of one missing update can a small adapter reproduce?",
        "",
        "The [rank 16 projection](ACTIVATIONS.md#can-a-small-down-projection-replace-one-missing-block) predicts a single missing block’s contribution. Low2 supplies targets to Plus13 and Plus17. Omit6 supplies targets to Open2 and Span2. Each donor and recipient produced identical features and residuals at the preceding block on all 2,044 sampled positions. Each adapter adds 184,320 parameters and 368,960 bytes. Totals include the adapter. The donor is absent at deployment.",
        "",
        "Phase balances tasks, prompts and stages. Uniform weights each token equally. Shift reassigns targets to different prompts within task and stage. Context, opening and later report held-out residual error as a fraction of the unedited error. Lower is better. Agreement counts top predictions matching the local donor across 44 prompts excluded from fitting. Divergence averages 1 − exp(−KL) equally by task and split. The two halves each contain 22 prompts used in previous diagnostics. Removing every adapter restored the original logits exactly. None of these measures scores the 120B teacher’s behavior.",
        "",
        "| File | Missing block | Context | Opening | Later | Agreement | Divergence | First half | Second half | Parameters | Bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(line for k in ready for line in diagnostics(k)),
        "",
        *directions(ready),
        *repeat(ready),
        *centered(ready),
        *choices(),
        *outcomes(ready),
    ]


def directions(ready):
    rows = []
    errors = []
    for k in ready:
        if not parts.marker(k).exists():
            continue
        parts.checked(k + "-shared")
        split = read(parts.marker(k))["data"]
        errors.append(max(split["error"], split["reverse_error"]))
        profiles = split["profiles"].copy()
        floor = {}
        if pair.marker(k).exists():
            pair.checked(k + "-both")
            adjusted = read(pair.marker(k))["data"]
            profiles.update(adjusted["profiles"])
            floor.update(adjusted["floor"])
        scores = {}
        for study in (fit, parts, pair):
            if replay.marker(k, study).exists():
                scores.update(replay.checked(k, study))
        for m in (*parts.ALL, *pair.MODES):
            if m not in profiles:
                continue
            v = profiles[m]
            label = "phase" if m in parts.MODES else m
            rows.append(
                row(
                    k + "-" + m,
                    *(f"{v[q]:.4f}" for q in parts.SUMMARY),
                    f"{floor[label]:.4f}" if label in floor else "–",
                    scores[m][0] if m in scores else "–",
                    f"{scores[m][1]:.4f}" if m in scores else "–",
                )
            )
    if not rows:
        return []
    return [
        "### Does the adapter follow the problem when the rule changes?",
        "",
        "The [decomposition](ACTIVATIONS.md#which-part-of-a-repair-follows-the-individual-problem) freezes the output directions learned by Phase. Shared fits the average target in each of seven task and stage groups. Detail fits deviations within those groups. Reverse subtracts Detail from Shared. Each component can use cues in the input. The output basis was learned with complete supervision.",
        "",
        f"After export the maximum relative error in recombining these writes or reversing the deviations was {max(errors):.5f} across the four models’ recorded positions. Each deployment carries one adapter. The [paired intervention](ACTIVATIONS.md#is-the-projection-missing-the-direction-or-the-input-signal) adds twelve rule differences to the fit. Input uses those differences only to estimate coefficients, Basis only to select output directions and Both in both steps. Each file has the same storage cost as its Phase counterpart.",
        "",
        "Mean and Centered split opening error across the 44 check prompts into the error of task means and the error after subtracting those means. Switch compares the predicted and true change in the missing update when two instruction tokens change in twelve rule pairs. All three errors divide by the size of the corresponding original signal. Zero is perfect and one is the error of predicting zero. Gain measures the signed projection onto the true change. Off-axis measures the remaining perpendicular component. A perfect prediction has gain one and off-axis zero.",
        "",
        "Floor is the lowest possible switch error with the saved output directions, even if the required change were known. This uses the check targets only for diagnosis. Agreement and Divergence come from independent runtime replay against the local donor. Every completed replay includes an exact rollback. These measurements cannot establish task success.",
        "",
        "| File | Mean | Centered | Switch | Gain | Off-axis | Floor | Agreement of 44 | Divergence |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def repeat(ready):
    rows = []
    for k in ready:
        if not replication.marker(k, True).exists():
            continue
        results = replication.checked(k)
        for name, n in replication.SIZES.items():
            original = results["constant"][name][2]
            rows.append(
                row(
                    k,
                    name,
                    n,
                    f"{100 * original:.2f}%",
                    *(
                        f"{results[m][name][j]:.4f}"
                        for j in (0, 1)
                        for m in replication.MODES
                    ),
                )
            )
    if not rows:
        return []
    return [
        "### What changed after removing the average instruction response?",
        "",
        "The [replication](ACTIVATIONS.md#does-the-repair-track-different-clues-under-the-same-instruction) uses 170 pairs solved by the teacher in three additional panels with the same instruction change. The last two panels use 50 different curriculum pairs without supplied work. These examples lie outside the fit. Each row compares the donor update change against the correction predicted on the same features in the smaller file. Inputs matched byte for byte on 440 prompts per block.",
        "",
        "Variation is the fraction of squared change remaining after removing the panel’s average change. The first five errors use the whole change. The last five subtract each panel mean separately for predictions and targets to isolate variation between problems. Fixed predicts the average rule change from the training pairs and always leaves all variation unexplained. Lower errors are better. These scores describe activations at one site.",
        "",
        "| File | Panel | Pairs | Variation | Fixed | Phase | Input | Basis | Both | Fixed centered | Phase centered | Input centered | Basis centered | Both centered |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def centered(ready):
    rows = []
    for k in ready:
        if not screen.marker(k).exists():
            continue
        data = screen.checked(k)
        for name in screen.PANELS:
            v = data[name]
            rows.append(
                row(
                    k,
                    name,
                    replication.SIZES[name],
                    *(f"{v[m][1]:.4f}" for m in screen.METHODS),
                    f"{v['center68'][2]:.4f}",
                    f"{v['oracle']:.4f}",
                    f"{v['both'][0]:.4f}",
                    f"{v['center68'][0]:.4f}",
                )
            )
    if not rows:
        return []
    return [
        "### Can the fit track variation across rule switches?",
        "",
        "This [exploratory screen](ACTIVATIONS.md#can-supervision-target-the-variation-between-problems) uses the previously inspected Confirmation panel for training. Only the remaining panels appear below. The new target is the difference between each pair’s response and the average response to a change of rule. Center12 uses twelve training pairs. Center68 adds the 56 teacher successes from Confirmation. Rotate reassigns those centered targets across problems within each training group. All fits keep the original supervision and the Both objective.",
        "",
        "The first six errors measure the variation left unexplained, relative to a constant switch response. Floor is the lowest possible centered error with the output directions learned by Center68. Oracle fits sixteen directions to the test answers themselves and provides only an optimistic bound. The final columns include the average change again. The new matrices are evaluated in floating point on saved inputs. Scores below one can still leave most of the original error.",
        "",
        "| File | Panel | Pairs | Phase | Both | Center12 | Rotate12 | Center68 | Rotate68 | Floor | Oracle | Both overall | Center68 overall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def choices():
    rows = []
    for k in choice.ARMS:
        if not choice.marker(k).exists():
            continue
        result = choice.checked(k)
        for panel in choice.TEST:
            reference = result["both"][panel][0]
            for m in choice.CASES:
                binary, whole, margin = result[m][panel]
                rows.append(
                    row(
                        k,
                        panel,
                        m,
                        replication.SIZES[panel],
                        len(binary),
                        len(binary - reference),
                        len(reference - binary),
                        len(whole),
                        f"{margin:+.4f}",
                    )
                )
    if not rows:
        return []
    return [
        "### Did a better representation of the rule change the answer?",
        "",
        "The [answer test](ACTIVATIONS.md#do-the-centered-repairs-change-the-answer) uses the three blocks that passed the screen. Center68 and Rotate68 use the same 368,960 bytes as Phase and Both. The change in measured error after export was below 0.001. Donor is the local model with the block restored. Removing the adapters recovered all original logits in the final replay.",
        "",
        "The teacher solved these cases with 768 tokens per turn. Here the student’s work field is closed empty. Two choices requires the correct name to beat the opposite name on both questions. Gains and losses are relative to Both. Full vocabulary requires the correct name to rank first on both questions. Margin averages the correct logit minus the opposite logit across individual prompts. This comparison uses the same two panels as the screen. It is an immediate answer diagnostic without a matched deliberation budget.",
        "",
        "| File | Panel | Intervention | Pairs | Two choices | Gains | Losses | Full vocabulary | Mean margin |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
