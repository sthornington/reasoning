"""Compare actual widths, paired activations and unassisted decisions."""

import random
from math import sqrt
from statistics import mean

import capacity_codes as codes
import capacity_cross as cross
import capacity_lessons as lessons
import capacity_live as c
import capacity_prefix as prefix
import channel_amplitude as amplitude
import channel_consensus as consensus
import channel_contrast as contrast
import channel_coverage as coverage
import channel_decision as decision
import channel_drift
import channel_feedback as feedback
import channel_geometry
import channel_joint as joint
import channel_phase
import channel_rounding
import channel_slots as slots
import channel_source as source_input
import channel_transfer as remap
import channel_vote as vote
import channel_wide as wide
import evidence_gain as eg
import evidence_match_report
import evidence_weight as ew
import gain_routes as routes
import puzzle_errors
import reconstruction_report as rec
import record_return as returned
import record_transfer as trans
import slot_report
import verb_rows
from followups import row

m, g = c.m, c.g
REFS = {
    "teacher": "120B teacher",
    c.z.t.INTACT: "Intact 3.22B",
    cross.HI: "Unfitted 2.69B",
    cross.LO: "Unfitted 2.08B",
    m.WIDE: "Wide 2.69B",
    m.NARROW: "Narrow 2.08B",
}
LABELS = {**REFS, **m.ALL}
CONTROLS = {
    **{
        verb_rows.key(n, "matched"): (
            vote.sources(n)[0],
            verb_rows.key(n, "pooled"),
            verb_rows.key(n, "reversed"),
            c.z.t.INTACT,
        )
        for n in slots.SIZES
    },
    **{
        vote.key(n, "high"): (
            *vote.sources(n),
            vote.key(n, "low"),
            vote.key(n, "random"),
            c.z.t.INTACT,
        )
        for n in slots.SIZES
    },
    **{
        consensus.key(n, "agree"): (
            slots.key(n, "anchor"),
            consensus.key(n, "mean"),
            consensus.key(n, "roll"),
            c.z.t.INTACT,
        )
        for n in slots.SIZES
    },
    **{
        slots.key(n, "anchor"): (
            source,
            slots.key(n, "fresh"),
            slots.key(n, "random"),
            c.z.t.INTACT,
        )
        for n, source in slots.SIZES.items()
    },
    **{
        channel_phase.key(layout, "paired"): (
            remap.key(layout, "aligned"),
            channel_phase.key(layout, "reverse"),
            channel_phase.key(layout, "random"),
            source,
        )
        for layout, source in remap.TARGETS.items()
    },
    **{
        remap.key(layout, "aligned"): (
            source,
            remap.DONOR,
            *(remap.key(layout, method) for method in remap.METHODS[1:]),
            c.z.t.INTACT,
        )
        for layout, source in remap.TARGETS.items()
    },
    returned.STOP: (trans.PARENT, trans.MATCH, returned.FLAT, returned.STAY),
    returned.FLAT: (trans.PARENT, trans.MATCH),
    returned.STAY: (trans.PARENT, trans.MATCH),
    trans.MATCH: (trans.PARENT, trans.OFFSET, trans.REVERSE, joint.BASE),
    trans.OFFSET: (trans.PARENT,),
    trans.REVERSE: (trans.PARENT,),
    source_input.FIXED: (feedback.LOCAL, joint.JOINT, joint.BASE),
    source_input.STREAM: (feedback.LOCAL, joint.JOINT, joint.BASE),
    coverage.FIXED: (source_input.FIXED, joint.JOINT, coverage.STREAM, c.z.t.INTACT),
    coverage.STREAM: (feedback.LOCAL, source_input.STREAM, c.z.t.INTACT),
    decision.MATCH: (decision.SIGN, joint.JOINT, joint.BASE, c.z.t.INTACT),
    decision.SIGN: (joint.JOINT, joint.BASE, c.z.t.INTACT),
    amplitude.PAIRED: (amplitude.PLAIN, amplitude.ROTATE, joint.JOINT, c.z.t.INTACT),
    amplitude.PLAIN: (joint.JOINT, c.z.t.INTACT),
    amplitude.ROTATE: (joint.JOINT, c.z.t.INTACT),
    feedback.MATCH: (
        feedback.LOCAL,
        feedback.ROTATE,
        joint.JOINT,
        joint.BASE,
        c.z.t.INTACT,
    ),
    feedback.LOCAL: (joint.JOINT, joint.BASE),
    feedback.ROTATE: (joint.JOINT, joint.BASE),
    contrast.DECISIONS[0]: (
        contrast.keys(19, timing=True)[1],
        *contrast.keys(19),
        joint.JOINT,
        joint.BASE,
        c.z.t.INTACT,
    ),
    contrast.DECISIONS[1]: (
        contrast.keys(24, timing=True)[1],
        *contrast.keys(24),
        wide.JOINT,
        cross.HI,
        c.z.t.INTACT,
    ),
    contrast.keys(19)[0]: (joint.JOINT, contrast.keys(19)[1], joint.BASE, c.z.t.INTACT),
    contrast.keys(24)[0]: (wide.JOINT, contrast.keys(24)[1], cross.HI, c.z.t.INTACT),
    routes.TARGET: (
        routes.PARENT,
        routes.COMMON,
        routes.SHUFFLED,
        ew.SOURCE,
        codes.BASE,
    ),
    routes.COMMON: (routes.PARENT, ew.SOURCE),
    routes.SHUFFLED: (routes.PARENT, ew.SOURCE),
    wide.JOINT: (cross.HI, wide.SIGN, c.z.t.INTACT),
    wide.SIGN: (cross.HI,),
    eg.TARGET: (eg.PARENT, eg.COMMON, eg.SHUFFLED, ew.SOURCE, codes.BASE),
    eg.COMMON: (eg.PARENT, eg.SHUFFLED, ew.SOURCE, codes.BASE),
    eg.SHUFFLED: (eg.PARENT, ew.SOURCE, codes.BASE),
    ew.CONTRAST: (ew.SOURCE, ew.PLAIN, ew.QUIET),
    ew.PLAIN: (ew.SOURCE,),
    ew.QUIET: (ew.SOURCE,),
    prefix.PREFIX: (codes.BASE, codes.CHOSEN, prefix.FULL, prefix.QUIET),
    prefix.FULL: (codes.BASE, codes.CHOSEN),
    prefix.QUIET: (codes.BASE, codes.QUIET),
    joint.BASE: (cross.HI, cross.LO, c.z.t.INTACT),
    codes.CHOSEN: (codes.BASE, codes.QUIET, codes.REVERSE),
    joint.JOINT: (joint.BASE, joint.SIGN),
    lessons.SEQ: (lessons.ALONE, lessons.FIRST, cross.FULL),
    m.BEST: (m.OPPOSITE, m.LOCAL),
    cross.FULL: (m.BEST,),
}


def turnover(teacher, models):
    """Compare identities on the teacher's successes, retaining gains and losses."""
    for trial, references in CONTROLS.items():
        if trial not in models:
            continue
        after = models[trial] & teacher
        for control in references:
            if control not in models:
                continue
            before = models[control] & teacher
            yield (
                LABELS[trial],
                LABELS[control],
                len(teacher),
                len(before & after),
                len(after - before),
                len(before - after),
                len(teacher - (before | after)),
            )


def compare_errors(own, other):
    if len(own) != 32 or len(other) != 32 or not min(other) > 0:
        raise ValueError("Incomplete replication pairs")
    rng = random.Random(831972)

    def change(ids):
        return 1 - (sum(own[i] for i in ids) / sum(other[i] for i in ids)) ** 0.5

    groups = [range(pos, pos + 4) for pos in range(0, 32, 4)]
    samples = sorted(
        change([i for group in groups for i in rng.choices(group, k=4)])
        for _ in range(10000)
    )
    return [
        sum(a < b for a, b in zip(own, other, strict=True)),
        f"{change(range(32)):+.2%}",
        f"{samples[249]:+.2%} to {samples[9749]:+.2%}",
    ]


def internal(data):
    panel = data["discovery"]
    ranks = []
    for i in range(m.COUNT):
        own, swapped = [m.x.error(panel, v) for v in panel["layers"][str(i)]]
        ranks.append(
            row(
                i,
                f"{panel['local'][i]:.4f}",
                f"{own:.4f}",
                f"{swapped:.4f}",
                f"{m.x.score(panel, i):+.5f}",
                *("Wide" if i in data["plans"][k] else "Narrow" for k in m.FILES),
            )
        )
    rep = data["repeat"]
    costs = []
    for k in (m.WIDE, m.NARROW, *m.FILES):
        if k in m.FILES:
            v = data["files"][k]
            loss = rep["models"][k]
        else:
            v = m.w.d.checked(k)
            loss = rep["cut"] if k == m.NARROW else [0.0] * len(rep["cut"])
        wins = sum(a < b for a, b in zip(loss, rep["cut"], strict=True))
        costs.append(
            row(
                LABELS[k],
                f"{v['parameters']:,}",
                f"{v['bytes']:,}",
                f"{m.x.error(rep, loss):.4f}",
                wins,
            )
        )
    return [
        "### Where should the 2.39B model keep more channels?",
        "",
        "The [layer allocation study](ACTIVATIONS.md#where-should-we-spend-half-of-the-available-feed-forward-width) combines individually selected, refitted feed-forward layers from two fixed files. One of each pair of adjacent layers has 6,144 channels and the other has 3,584. Each deployment is one local GGUF file. The three intermediate layouts use the local runtime with support for different widths across layers. We have not tested this loader on a Mac.",
        "",
        "Error measures how much the final hidden response to a changed premise differs from the wide model, normalized by the energy of that model's response. Lower is better. Wins count the 32 replication pairs with strictly less error than the narrow model. We verified the source bytes, exact replay of reloaded matrices and rollback. These comparisons do not measure solved problems.",
        "",
        "| File | Parameters | File bytes | Error | Wins /32 |",
        "|---|---:|---:|---:|---:|",
        *costs,
        "",
        "The next comparison measures the reduction in relative error for Selected against each equal-size control. A positive number favors Selected. The exploratory 95% interval uses 10,000 paired resamples within each skill and difficulty group. Wins count individual pairs with lower error than that control.",
        "",
        "| Control | Wins /32 | Reduction | 95% interval |",
        "|---|---:|---:|---:|",
        *(
            row(LABELS[k], *compare_errors(rep["models"][m.BEST], rep["models"][k]))
            for k in (m.OPPOSITE, m.LOCAL)
        ),
        "",
        f"Before allocation the narrow file had relative error {m.x.error(panel, panel['cut']):.4f} on the 16 discovery pairs. Each row restores only that layer. Local gives mean squared change in its output at the last prompt token. Own and Swapped measure final relative error with the restored correction on its original prompt and on its partner. The score takes the smaller of the gain in Own and half the advantage over Swapped. Selected gives width to the higher score in each pair. Opposite reverses that choice. Local change uses the larger local measurement.",
        "",
        "| Layer | Local | Own | Swapped | Score | Selected | Opposite | Local change |",
        "|---:|---:|---:|---:|---:|---|---|---|",
        *ranks,
        "",
    ]


def projections():
    if not cross.DONE.exists():
        return []
    scores = cross.checked()["scores"]
    rows = []
    for k in (m.BEST, *m.RAW):
        for mask in ("all",) if k == m.BEST else cross.POSITIONS:
            item = scores[k][mask]
            rows.append(
                row(
                    LABELS[k],
                    mask.title(),
                    *(sum(item["start"][i::2]) for i in range(2)),
                    *(f"{mean(item['margin'][i::2]):+.3f}" for i in range(2)),
                )
            )
    return [
        "### Do the refitted down projections change when search starts?",
        "",
        "The [projection test](ACTIVATIONS.md#did-the-projection-refit-suppress-tool-use-at-239b) keeps the selected layout, channels, file size and parameter count fixed. Wide unfitted restores the original down columns in the 13 wide layers. Narrow unfitted does the same in the other 13. No refit restores both groups. We checked every changed tensor, replay from disk and rollback.",
        "",
        "On each of 24 paired prompts, we measure the first token with the measurement missing and supplied. The intervention affects the last prompt token, earlier tokens or all tokens. The margin is the best web prefix logit minus the strongest alternative, averaged across cases. A start alone earns no task credit.",
        "",
        "| File | Positions | Missing starts /24 | Supplied starts /24 | Missing margin | Supplied margin |",
        "|---|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def interactions():
    if not joint.DONE.exists():
        return []
    rows = channel_tables(joint.checked(), m.UNIFORM)
    if wide.DONE.exists():
        labels = {k: LABELS[v] for k, v in wide.ROLES.items()}
        rows.extend(channel_tables(wide.checked(), labels, larger=True))
    return rows


def channel_tables(data, labels, *, larger=False):
    files = data["files"]
    base = files[joint.BASE]

    def total(v):
        return sum(layer["actual"] for layer in v["layers"])

    rows, comparisons = [], []
    for k in m.UNIFORM:
        item = files[k]
        moves = sum(len(layer["steps"]) for layer in item["layers"])
        changed = sum(
            len(set(v) - set(u))
            for u, v in zip(base["indices"], item["indices"], strict=True)
        )
        local = [sum(v) for v in zip(*item["local"], strict=True)]
        rows.append(
            row(
                labels[k],
                moves,
                changed,
                f"{1 - total(item) / total(base):+.2%}",
                *(f"{sqrt(local[i] / local[3]):.4f}" for i in (0, 2)),
                *(
                    f"{m.x.error(data, item[field]):.4f}"
                    for field in ("unpacked", "losses")
                ),
            )
        )
        if k != joint.JOINT:
            comparisons.append(
                row(
                    labels[k],
                    *compare_errors(files[joint.JOINT]["losses"], item["losses"]),
                )
            )
    title = "Can channels compensate for each other at 2.39B?"
    link = "do-channel-interactions-help-the-239b-deployment"
    if larger:
        title = "Does joint channel selection transfer to 2.69B?"
        link = "does-joint-channel-selection-repeat-at-269b"
    return [
        "### " + title,
        "",
        f"The [uniform deployments](ACTIVATIONS.md#{link}) each keep {base['widths'][0]:,} channels per layer, {base['parameters']:,} parameters and {base['bytes']:,} bytes. Individual keeps channels with the largest separate contributions. Joint exchanges channels to reduce the combined error from removing them. Scrambled changes signs during selection only. The three files use the original columns without a refit. We verified the packed tensors, readback, intervention and rollback.",
        "",
        *(
            [
                "The rebuilt individual control matched the earlier unfitted 2.69B file byte for byte. We used the same calibration examples, exchange limit and search procedure at both widths.",
                "",
            ]
            if larger
            else []
        ),
        "Moves counts accepted exchanges across 26 layers. Changed counts new survivors relative to Individual. Fit reduction measures the decrease in squared calibration error with the true signs. Local measures relative output error on separate prompts at the original layer inputs. Premise measures error in the final response to a changed premise relative to the intact 3.22B model. Lower errors are better. The two measurements show the effect of re-encoding the down projections.",
        "",
        "| File | Moves | Changed | Fit reduction | Local before | Local packed | Premise before | Premise packed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Joint wins a pair when its packed premise error is lower than that of the control. The intervals resample pairs within each skill and difficulty group. The primary comparison uses complete answers in the reasoning panels below.",
        "",
        "| Control | Wins /32 | Reduction | 95% interval |",
        "|---|---:|---:|---:|",
        *comparisons,
        "",
    ]


def source_comparisons(groups, kept):
    """Compare one change at a time, keeping the four outcomes of each pair together."""
    fixed, local = source_input.FIXED, feedback.LOCAL
    joint_file, stream = joint.JOINT, source_input.STREAM
    pairs = [(fixed, local), (joint_file, stream), (joint_file, fixed), (stream, local)]
    changes = [
        row(LABELS[new], LABELS[old], *rec.comparison(groups, kept[old], kept[new]))
        for new, old in pairs
    ]
    interaction = rec.interaction(
        groups, kept[local], kept[fixed], kept[stream], kept[joint_file]
    )
    return changes, interaction


def source_skills(groups, kept):
    """Explore concentration of the coverage effect, retaining paired outcomes."""
    for grid, label in [(True, "Grid"), (False, "Other skills")]:
        strata = {k: v for k, v in groups.items() if (k == "grid") == grid}
        if not strata:
            continue
        target = set.union(*strata.values())
        for name, old, new in (
            ("Intact", source_input.FIXED, joint.JOINT),
            ("Earlier cuts", feedback.LOCAL, source_input.STREAM),
        ):
            yield row(
                name,
                label,
                len(target),
                *rec.comparison(strata, kept[old] & target, kept[new] & target),
            )


def coordinate_diagnostics(questions, records):
    """Separate matching the last step from tracking the preceding route."""
    import re

    from reasoning_guard_report import shaped

    pairs = [q for q in questions if q.domain == "grid"]
    rows = [r for r in records if r["domain"] == "grid"]
    if not pairs or [q.uid for q in pairs] != [r["uid"] for r in rows]:
        raise ValueError("Misaligned coordinate questions")
    nonzero = valid = plus_one = correct = only_last = 0
    for i in range(0, len(pairs), 2):
        a, b = pairs[i : i + 2]
        first, last = rows[i : i + 2]
        stem, end = a.prompt.split("Finally go ")
        other, second = b.prompt.split("Finally go ")
        position = re.search(r"\(x,y\)=\((\d+),(\d+)\)", stem)
        match = re.fullmatch(
            r"(right|up) (\d+)\. What is the final ([xy]) coordinate\? Return an integer\.",
            end,
        )
        if not match or not position:
            raise ValueError("Changed coordinate template")
        direction, step, axis = match.groups()
        start = int(position[1 if axis == "x" else 2])
        directions = {"right": 1, "left": -1} if axis == "x" else {"up": 1, "down": -1}
        moves = re.findall(r"(left|right|up|down) (\d+)", stem)
        delta = sum(directions.get(d, 0) * int(n) for d, n in moves)
        if (
            a.uid[:-1] != b.uid[:-1]
            or stem != other
            or not moves
            or directions.get(direction) != 1
            or second != end.replace(f" {step}.", f" {int(step) + 1}.", 1)
            or int(a.answer) != start + delta + int(step)
            or int(b.answer) != int(a.answer) + 1
        ):
            raise ValueError("Unexpected coordinate change")
        nonzero += delta != 0
        if all(r["done"] and shaped(q, r["pred"]) for q, r in ((a, first), (b, last))):
            valid += 1
            left, right = int(first["pred"]), int(last["pred"])
            plus_one += right == left + 1
            only_last += delta != 0 and left == start + int(step) and right == left + 1
        correct += first["correct"] and last["correct"]
    return [len(pairs) // 2, nonzero, valid, plus_one, only_last, correct]


def crossed_inputs():
    if not source_input.DONE.exists():
        return []
    fixed, local = source_input.FIXED, feedback.LOCAL
    stream = source_input.STREAM
    files = {
        k: v
        for d in (source_input.checked(), feedback.checked(), joint.checked())
        for k, v in d["files"].items()
    }
    keys = (fixed, local, joint.JOINT, stream)
    estimates = [
        row(
            LABELS[new],
            LABELS[old],
            *compare_errors(files[new]["losses"], files[old]["losses"]),
        )
        for new, old in [
            (fixed, local),
            (joint.JOINT, stream),
            (joint.JOINT, fixed),
            (stream, local),
        ]
    ]
    lines = [
        "### Do internal errors and autonomous behavior favor the same cuts?",
        "",
        "The first two comparisons use intact inputs instead of applying earlier cuts. The last two replace 200 decision positions with 2,176 positions across each set of sequences. A positive reduction means less final response error for the candidate on 32 premise pairs. The intervals resample the four pairs within each of eight tasks.",
        "",
        "| Candidate | Reference | Lower error /32 | Reduction | 95% interval |",
        "|---|---|---:|---:|---|",
        *estimates,
        "",
    ]
    if all(c.marker(k, "direct").exists() for k in keys):
        from collections import Counter

        a = g.t.checked("teacher", "direct", keep_reading=True)[0]["reading"]
        b = g.checked("teacher", "direct")[0]["reading"]
        actions = []
        for k in keys:
            scores, doc = c.checked(k, "direct")
            starts = Counter(
                q["actions"][0][0]
                for catalog in ("first", "second")
                for q in doc[catalog]["rows"]
            )
            calls = starts["facts"] + starts["web"]
            if sum(starts.values()) != 240:
                raise ValueError("Incomplete action history")
            first, second = scores["first"], scores["second"]
            actions.append(
                row(
                    LABELS[k],
                    calls,
                    starts["answer"],
                    240 - calls - starts["answer"],
                    len(first["tools"]) + len(second["minimal"]),
                    len(first["reading"]) + len(second["reading"]),
                    len(first["reading"] & a) + len(second["reading"] & b),
                    f"{sum(doc['buffers'].values()):,.1f}",
                    f"{doc['first']['seconds'] + doc['second']['seconds']:.2f}",
                )
            )
        lines += [
            "With 24 tokens per reply, first actions cover 192 searches and 48 readings across both catalogs. Calls count parsed requests to either tool. Other includes invalid replies and timeouts. Kept uses the short teacher’s correct readings. Time sums batched runs without loading. MiB counts server buffers.",
            "",
            "| File | Calls | Answer | Other | Search /192 | Reading /48 | Kept /33 | MiB | Seconds |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *actions,
            "",
        ]
    for panel, bench in {"fresh": c.fresh, **rec.ua.PANELS}.items():
        if not all(c.marker(k, panel).exists() for k in keys):
            continue
        teacher = rec.get(bench, panel, "teacher")
        measured = {k: c.checked(k, panel) for k in keys}
        outcomes = {k: v[0] for k, v in measured.items()}
        groups, kept = rec.matched(teacher, outcomes)
        rows, interaction = source_comparisons(groups, kept)
        lines += [
            f"On {panel.title()}, each file received 768 tokens per question or turn. Count both answers correct on the same {len(teacher['pairs'])} pairs the teacher solved. The descriptive intervals resample teacher successes within each skill.",
            "",
            "| Candidate | Reference | Reference kept | Candidate kept | Both | Gain | Loss | Net | 95% interval |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
            *rows,
            "",
            "The interaction measures how much the advantage of intact inputs changed when coverage increased. All four outcomes for a pair travel together in resampling.",
            "",
            "| More positions after cuts | More positions intact | Intact at 200 | Intact at 2,176 | Interaction | 95% interval |",
            "|---:|---:|---:|---:|---:|---|",
            row(*interaction),
            "",
            "After reviewing Fresh, we separated grid tasks from the other skills. Each row compares 2,176 distributed positions against the 200 decision positions at the same input source.",
            "",
            "| Inputs | Tasks | Teacher | Decisions | Distributed | Both | Gain | Loss | Net | 95% interval |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
            *source_skills(groups, kept),
            "",
        ]
        if panel == "fresh":
            questions = bench.panel()[0]
            lines += [
                "Grid here means following a route to a coordinate. The paired routes differ by one unit in the final move. Earlier moves matter when their net effect on the requested axis is nonzero. Integer requires two valid numbers. Step counts two integers rising by one, even if both are wrong. Last only counts wrong pairs that match adding only the final move to the start. These are output checks and cannot identify the internal calculation.",
                "",
                "| File | Pairs | Earlier moves matter | Integer | Step | Last only | Both right |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *(
                    row(LABELS[k], *coordinate_diagnostics(questions, doc["rows"]))
                    for k, (_, doc) in measured.items()
                ),
                "",
            ]
    return lines


def gain_comparisons():
    if not amplitude.DONE.exists():
        return []
    data = amplitude.checked()
    files = data["files"]
    scores = {joint.JOINT: data["cut"], **{k: v["losses"] for k, v in files.items()}}
    rows = []
    for k in files:
        for ref in (joint.JOINT, amplitude.PLAIN, amplitude.ROTATE):
            if ref == joint.JOINT or k == amplitude.PAIRED:
                rows.append(
                    row(LABELS[k], LABELS[ref], *compare_errors(scores[k], scores[ref]))
                )
    return [
        "The 32 pairs stay matched across files. Positive reductions mean the candidate was closer to the intact response. Intervals resample within task.",
        "",
        "| Candidate | Reference | Lower error /32 | Reduction | 95% interval |",
        "|---|---|---:|---:|---|",
        *rows,
        "",
    ]


def propagated():
    if not feedback.DONE.exists():
        return []
    study = feedback.checked()
    files = study["files"]
    base = joint.checked()["files"]
    ref = base[joint.BASE]
    metrics = []
    for k in m.FEEDBACK:
        v = files[k]
        layers = v["layers"]
        entered = sum(
            len(set(second) - set(first))
            for first, second in zip(ref["indices"], v["indices"], strict=True)
        )
        metrics.append(
            row(
                LABELS[k],
                sum(len(x["steps"]) for x in layers),
                entered,
                f"{1 - sum(x['after'] for x in layers) / sum(x['before'] for x in layers):.2%}",
                f"{sum(x['packed_loss'] for x in layers):.1f}",
                *(f"{m.x.error(study, v[key]):.4f}" for key in ("unpacked", "losses")),
            )
        )
    comparisons = [
        row(LABELS[k], *compare_errors(files[feedback.MATCH]["losses"], v["losses"]))
        for k, v in [
            (feedback.LOCAL, files[feedback.LOCAL]),
            (feedback.ROTATE, files[feedback.ROTATE]),
            (joint.JOINT, base[joint.JOINT]),
            (joint.BASE, ref),
        ]
    ]
    return [
        "### Can the next cut compensate for earlier quantized cuts?",
        "",
        f"Each [channel selection](ACTIVATIONS.md#can-individual-channel-selection-compensate-for-earlier-quantized-cuts) retains 4,864 channels per layer and produces a standalone file with {ref['parameters']:,} parameters in {ref['bytes']:,} bytes. Each layer sees the effects of its own earlier cuts after quantization. Matched uses the current example's error, Local ignores the error and Rotated uses another example's error from the same group.",
        "",
        "Changed counts new survivors compared with the fixed individual selection. Fit reduction compares each method against its own initial cost at the same input. Each method optimizes a different cost. Packed loss sums squared deviations from the intact residual stream across all training positions and layers. The last two columns use the same 32 independent pairs and measure relative change error before and after packing.",
        "",
        "| File | Exchanges | Changed | Fit reduction | Packed loss | Before packing | After packing |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *metrics,
        "",
        "Positive reductions favor the matched file. Descriptive 95% intervals resample whole pairs within skill and difficulty. The automatic reasoning and tool tests measure free generation separately.",
        "",
        "| Reference | Matched better /32 | Error reduction | Paired 95% interval |",
        "|---|---:|---:|---:|",
        *comparisons,
        "",
    ]


def contrasts():
    rows, comparisons, timing = [], [], []
    for n, source in contrast.SOURCES.items():
        if not contrast.marker(n).exists():
            continue
        data = contrast.checked(n)
        paired, rotated = contrast.keys(n)
        ref = source.checked()["files"]
        target = data["files"][paired]
        arms = [
            ("Individual", ref[joint.BASE], [[1.0] * 4] * m.COUNT),
            ("Joint", ref[joint.JOINT], [layer["joint"] for layer in target["layers"]]),
            ("Paired", target, [layer["matched"] for layer in target["layers"]]),
            (
                "Rotated",
                data["files"][rotated],
                [layer["matched"] for layer in data["files"][rotated]["layers"]],
            ),
        ]
        extra = None
        if contrast.marker(n, timing=True).exists():
            extra = contrast.checked(n, timing=True)["files"]
            decision, earlier = contrast.keys(n, timing=True)
            for key, label in [(decision, "Decision"), (earlier, "Earlier")]:
                entry = extra[key]
                arms.append(
                    (label, entry, [layer["matched"] for layer in entry["layers"]])
                )
        for label, item, ratios in arms:
            rows.append(
                row(
                    f"{n * 256:,}",
                    label,
                    sum(len(layer["steps"]) for layer in item["layers"]),
                    *(f"{mean(v):.4f}" for v in zip(*ratios, strict=True)),
                    *(
                        f"{m.x.error(data, item[f]):.4f}"
                        for f in ("unpacked", "losses")
                    ),
                )
            )
            if extra and label != "Decision":
                timing.append(
                    row(
                        f"{n * 256:,}",
                        label,
                        *compare_errors(extra[decision]["losses"], item["losses"]),
                    )
                )
            if label in ("Individual", "Joint", "Rotated"):
                comparisons.append(
                    row(
                        f"{n * 256:,}",
                        label,
                        *compare_errors(target["losses"], item["losses"]),
                    )
                )
    if not rows:
        return []
    return [
        "### Did protecting changes between decisions help?",
        "",
        "The [paired search](ACTIVATIONS.md#can-we-preserve-the-changes-that-a-decision-depends-on) tries to preserve changes in activations when one premise changes or evidence arrives. Rotated uses the same rows with mismatched partners. Joint uses ordinary activations alone. Each physical file matches its individual control in size. We replayed all exchanges, tested the packed tensors against an intervention in the wide model and verified rollback.",
        "",
        *(
            [
                "The [timing controls](ACTIVATIONS.md#does-the-position-of-a-decision-explain-the-benefit) preserve individual states without taking differences. Decision uses the same endpoints as Paired. Earlier moves each endpoint back 16 tokens. The middle state of each tool sequence occurs twice in both searches.",
                "",
            ]
            if timing
            else []
        ),
        "The first four errors average squared deletion error across layers relative to the individual cut. We score every method on the true pairings. The last two columns measure relative error in the final response to changed premises on 32 separate pairs, before and after packing. Lower is better.",
        "",
        "| Channels | Method | Exchanges | Ordinary | Question | Answer | Tool state | Premise before | Premise packed |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "A win means smaller packed premise error for Paired. Intervals resample pairs within each skill and difficulty. See the separate tests of [reasoning and games](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) and [tool use](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) for behavioral outcomes.",
        "",
        "| Channels | Control | Wins /32 | Reduction | 95% interval |",
        "|---:|---|---:|---:|---:|",
        *comparisons,
        "",
        *(
            [
                "This comparison counts wins for Decision. Earlier is the primary timing control. The last 16 tokens may also reveal information about the task.",
                "",
                "| Channels | Control | Wins /32 | Reduction | 95% interval |",
                "|---:|---|---:|---:|---:|",
                *timing,
                "",
            ]
            if timing
            else []
        ),
    ]


def paired_loss(before, after):
    """Resample six exhibits and two sets of six puzzle families independently."""
    if len(before) != 60 or len(after) != 60:
        raise ValueError("Expected a whole check split")
    values = [a - b for a, b in zip(before, after, strict=True)]
    groups = [
        [
            sum(values[i + j] + values[i + j + 1] for j in offsets)
            for i in range(0, 12, 2)
        ]
        for offsets in ((0, 12, 24), (36,), (48,))
    ]
    rng = random.Random(832124)
    samples = sorted(
        sum(sum(rng.choices(g, k=6)) for g in groups) / len(values)
        for _ in range(10000)
    )
    return [
        sum(v > 0 for v in values),
        f"{mean(values):+.4f}",
        f"{samples[249]:+.4f} to {samples[9749]:+.4f}",
    ]


def uncertainty(losses, key, labels):
    return [
        f"These comparisons count the check replies where {labels[key]} had lower loss than the reference. Reduction is the mean decrease in loss across all 60 replies. The exploratory 95% interval uses 10,000 paired resamples of six exhibits, six logic families and six letter families. Both instructions and all three actions on an exhibit stay together.",
        "",
        "| Reference | Lower loss /60 | Reduction | 95% interval |",
        "|---|---:|---:|---:|",
        *(
            row(labels[k], *paired_loss(losses[k][1]["all"], losses[key][1]["all"]))
            for k in labels
            if k != key
        ),
        "",
    ]


def replies():
    if not lessons.DONE.exists():
        return []
    data = lessons.checked()
    names = {
        cross.HI: "Unfitted 2.69B",
        cross.LO: "Unfitted 2.08B",
        cross.FULL: "Premise allocation",
        **m.LESSON,
    }
    costs = []
    for key, name in names.items():
        fit, held = data["losses"][key]
        costs.append(
            row(
                name,
                f"{mean(fit['all']):.4f}",
                f"{mean(held['all']):.4f}",
                *(
                    f"{mean(held['all'][i : i + lessons.PER]):.4f}"
                    for i in range(0, lessons.COUNT, lessons.PER)
                ),
            )
        )
    return [
        "### Did complete teacher replies identify which layers to narrow?",
        "",
        "The [allocation test](ACTIVATIONS.md#can-complete-120b-replies-determine-which-layers-to-narrow) uses two groups of 60 verified teacher replies. One group selects layer widths. The other checks the choices on different exhibits and puzzle families. We give each reply equal weight, averaging the negative log probability of all target tokens including the stop. Lower values are better. Each token receives the correct preceding text during this measurement. Free generation is tested separately.",
        "",
        "Sequential replies scores each choice with later layers already narrowed. Independent replies measures each layer in isolation. Independent first token uses only the first target token to select layers. Premise allocation uses the earlier activation exchanges. All four files have the same channel budget. All six use the original down columns without a refit.",
        "",
        "| File | Selection | Check | " + " | ".join(lessons.TASKS) + " |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
        *uncertainty(data["losses"], lessons.SEQ, names),
        "Each file below uses 6,144 channels in the listed layers and 3,584 in the other thirteen. The physical files were reloaded and their outputs checked against the interventions.",
        "",
        "| File | Wide layers | Parameters | File bytes |",
        "|---|---|---:|---:|",
        *(
            row(
                name,
                ", ".join(map(str, data["wide"][k])),
                f"{data['files'][k]['parameters']:,}",
                f"{data['files'][k]['bytes']:,}",
            )
            for k, name in m.LESSON.items()
        ),
        "",
    ]


def levels():
    if not codes.DONE.exists():
        return []
    data = codes.checked()
    count = data["count"]
    locations = []
    held_effects = {}
    for k in (codes.CHOSEN, codes.QUIET):
        held_effects[k] = []
        for i in data["sites"][k]:
            effects = [
                codes.layer_effect(data[split][str(i)]) for split in ("fit", "check")
            ]
            held_effects[k].append(effects[1])
            locations.append(
                row(
                    LABELS[k],
                    i,
                    *(
                        f"{mean(v[j : j + codes.P]):+.4f}"
                        for v in effects
                        for j in (0, codes.P)
                    ),
                )
            )
    chosen, quiet = (
        [mean(values) for values in zip(*held_effects[k], strict=True)]
        for k in (codes.CHOSEN, codes.QUIET)
    )
    stronger = sum(a > b for a, b in zip(chosen, quiet, strict=True))
    costs = []
    for k in (codes.BASE, *m.LEVELS):
        fit, held = data["losses"][k]
        costs.append(
            row(
                LABELS[k],
                f"{mean(fit['all']):.4f}",
                f"{mean(held['all']):.4f}",
                *(
                    f"{mean(held['all'][i : i + codes.P]):.4f}"
                    for i in range(0, lessons.COUNT, codes.P)
                ),
            )
        )
    return [
        "### Can direct three-bit edits restore missing requests?",
        "",
        "The [code intervention](ACTIVATIONS.md#can-the-existing-three-bit-weights-carry-a-complete-teacher-command) starts from Uniform individual. We replace the last prompt position's feed-forward output with the one from the same task with complete evidence. The control keeps the evidence missing and reverses the inequality, which leaves the required command unchanged. Positive values mean that the supplied evidence reduced the probability of starting the correct command more than the control did. Values are differences in mean negative log probability. Each column uses 12 cases.",
        "",
        "| Selection | Layer | Fit database | Fit web | Check database | Check web |",
        "|---|---:|---:|---:|---:|---:|",
        *locations,
        "",
        f"Averaging the four single-layer effects within each held-out request gives {mean(chosen):+.4f} for the chosen sites and {mean(quiet):+.4f} for the quiet sites. The chosen average was larger on {stronger} of {len(chosen)} requests. These requests share six exhibits.",
        "",
        f"We changed {count} {'entry' if count == 1 else 'entries'} per output row in four layers, {count * m.f.HIDDEN * 4:,} entries in total. The opposite edit reverses each change at the same location. The quiet edit uses the same number of changes at the control sites. We verified all scales, unedited tensors, exported code levels, file size and rollback.",
        "",
        "| Entries per row | Training loss at chosen sites |",
        "|---:|---:|",
        *(row(n, f"{mean(data['grid'][str(n)]['all']):.4f}") for n in codes.COUNTS),
        "",
        "Each score averages loss over complete verified teacher replies. Fit and Check use disjoint exhibits and puzzle families. The last five columns subdivide Check. Every token receives the correct preceding tokens. The autonomous trials below give no answer prefix.",
        "",
        "| File | Fit | Check | " + " | ".join(lessons.TASKS) + " |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
        *uncertainty(
            data["losses"],
            codes.CHOSEN,
            {k: LABELS[k] for k in (codes.BASE, *m.LEVELS)},
        ),
    ]


def native_budgets():
    import capacity_native as native

    rows = []
    previous = {}
    for extended in (False, True):
        records = {
            k: native.measured(k, extended=extended)
            for k in native.ROLES
            if native.marker(k, extended=extended).exists()
        }
        hits = {
            k: {key for key, (ok, _) in replies.items() if ok}
            for k, (replies, _) in records.items()
        }
        for k, (replies, done) in records.items():
            correct = hits[k]
            facts = sum(x[0] == x[2] for x in correct)
            target = hits.get("teacher")
            baseline = previous.get(k)
            rows.append(
                row(
                    native.ROLES[k],
                    96 if extended else 24,
                    done,
                    len(replies) - done,
                    len(correct) - facts,
                    facts,
                    len(target) if target is not None else "–",
                    len(target & correct) if target is not None else "–",
                    len(target - correct) if target is not None else "–",
                    len(correct & baseline) if baseline is not None else "–",
                    len(correct - baseline) if baseline is not None else "–",
                    len(baseline - correct) if baseline is not None else "–",
                )
            )
        previous = hits
    if not rows:
        return []
    return [
        "### Did the model finish the request?",
        "",
        "The [two direct response limits](ACTIVATIONS.md#can-a-longer-direct-response-distinguish-timeout-from-a-wrong-request) use identical questions. A strict command requires the correct tool and argument and a completed reply. The teacher columns compare the same cases at the same budget. Both, gained and lost compare the 96-token trial with the same checkpoint at 24 tokens. A dash means that comparison is unavailable. These prompts test the first action only.",
        "",
        "| Model | Tokens | Finished /144 | Cut off | Web /96 | Database /48 | Teacher | Shared | Missed | Both | Gained | Lost |",
        "|---|" + "---:|" * 11,
        *rows,
        "",
    ]


def card_orders():
    import capacity_native as native
    import capacity_order as order

    rows = []
    names = {**native.ROLES, **{k: LABELS[k] for k in order.FILES}}
    seen = {}
    for k, label in names.items():
        source = native if k in native.ROLES else order
        if source.marker(k).exists():
            seen[k] = (
                native.checked(k) if source is native else order.checked_choices(k)
            )
            totals = order.counts(seen[k])
            rows.append(
                row(
                    label,
                    *(
                        totals[key]
                        for key in (
                            "strict",
                            "follows",
                            "first",
                            "last",
                            "opposite",
                            "other",
                            "both",
                            "whole",
                            "database",
                            "distracted",
                        )
                    ),
                )
            )
    if not rows:
        return []
    comparison = []
    if "teacher" in seen:
        for k, choices in seen.items():
            if k == "teacher":
                continue
            for missing, label in ((False, "Web"), (True, "Database")):

                def successes(records, absent=missing):
                    return {
                        key
                        for key, (strict, _) in records.items()
                        if strict and (key[0] == key[2]) == absent
                    }

                a, b = successes(seen["teacher"]), successes(choices)
                comparison.append(
                    row(
                        names[k],
                        label,
                        len(a),
                        len(b),
                        len(a & b),
                        len(a - b),
                        len(b - a),
                    )
                )
    return [
        "### Does the student follow the exhibit name or the display order?",
        "",
        "The [matched replays](ACTIVATIONS.md#does-the-requested-name-control-which-date-the-file-chooses) use 12 pairs of cards. Strict counts valid web commands for the right month. The next five columns classify 48 comparisons that change only the requested name. We count the dates following WEB with or without a space for that diagnostic. Reversed means each request received the other date. Other includes missing dates.",
        "",
        "Both orders requires the right date for the same name and inequality after exchanging card positions. Complete requires correct dates for both names, both orders and both inequalities. For 48 missing-card controls, Database counts valid calls to the right exhibit and Distracted counts calls to either visible month, including joined dates. These are first turns only.",
        "",
        "| File | Strict /96 | Follows name | Always first | Always last | Reversed | Other | Both orders /48 | Complete /12 | Database /48 | Distracted /48 |",
        "|---|" + "---:|" * 10,
        *rows,
        "",
        *(
            [
                "The [three original dense checkpoints](ACTIVATIONS.md#does-the-tendency-to-copy-transfer-to-larger-unedited-checkpoints) use identical input tokens. The 120B teacher receives the same messages using its own direct template. All files have 24 tokens. We count strict first commands, including the exact argument. A correctly chosen date with a missing space earns no credit here.",
                "",
                "| Model | Request | Teacher | Student | Shared | Lost | Student only |",
                "|---|---|---:|---:|---:|---:|---:|",
                *comparison,
                "",
            ]
            if comparison
            else []
        ),
    ]


def continuations():
    from collections import Counter

    import capacity_space as space

    rows = []
    turns = {}
    common_rows = []
    for k in space.FILES:
        if not space.marker(k).exists():
            continue
        results, cases, records = space.checked(k)
        teacher = g.checked("teacher", "direct")[0]["minimal"]
        follow = {
            (q["name"], q["condition"], q["above"]): v["actions"][1][0]
            for q, v in zip(cases, records, strict=True)
        }
        turns[k] = results, follow
        for condition in g.CONDITIONS:
            selected = [
                (q, v)
                for q, v in zip(cases, records, strict=True)
                if q["condition"] == condition
            ]
            if not selected:
                continue
            ids = {(q["name"], condition, q["above"]) for q, _ in selected}
            pairs = {key for key in ids if key[2] and (*key[:2], False) in ids}
            minimal = ids & results["minimal"]
            rows.append(
                row(
                    LABELS[k],
                    condition,
                    len(ids),
                    len(ids & results["first"]),
                    sum(v["actions"][-1][0] == "answer" for _, v in selected),
                    len(ids & results["correct"]),
                    len(minimal),
                    len(ids & teacher),
                    len(minimal & teacher),
                    len(pairs),
                    sum(
                        key in minimal and (*key[:2], False) in minimal for key in pairs
                    ),
                )
            )
    if not rows:
        return []
    if len(turns) == len(space.FILES):
        common = set.intersection(*(result["first"] for result, _ in turns.values()))
        for k, (result, follow) in turns.items():
            kinds = Counter(follow[key] for key in common)
            valid = common & result["minimal"]
            common_rows.append(
                row(
                    LABELS[k],
                    len(common),
                    kinds["answer"],
                    kinds["facts"],
                    kinds["web"],
                    kinds["invalid"] + kinds["cutoff"],
                    len(valid),
                    len(common & teacher),
                    len(valid & teacher),
                )
            )
    return [
        "### What happens after inserting one missing space?",
        "",
        "Every [replayed first request in this diagnostic](ACTIVATIONS.md#does-a-missing-space-explain-the-failed-web-searches) originally failed the parser. The only change inserts a space between WEB and the date the student actually wrote. The same file reads the MCP response and continues under the original parser. Right counts first requests to the required source with the correct key. Verdict counts valid final syntax. Correct requires supporting calls and accurate evidence. Minimal also requires exactly the necessary calls in order. Shared counts minimal successes also solved by the unassisted short teacher. Pairs require both comparison directions to enter the diagnostic. The strict scores are unchanged.",
        "",
        "| File | Condition | Calls | Right | Verdict | Correct | Minimal | Teacher | Shared | Pairs | Both minimal |",
        "|---|---|" + "---:|" * 9,
        *rows,
        "",
        *(
            [
                "Both files chose the same correct first request on the common subset below after the single space was inserted. We compare their next action on these identical histories. This subset was identified after observing the results.",
                "",
                "| File | Common | Verdict next | Database next | Web next | Invalid or timeout | Minimal | Teacher | Shared |",
                "|---|" + "---:|" * 8,
                *common_rows,
                "",
            ]
            if common_rows
            else []
        ),
    ]


def prefixes():
    if not prefix.DONE.exists():
        return []
    doc = prefix.checked()
    targets = doc["lengths"]
    prior = codes.checked()["losses"]
    scores = {**{k: prior[k] for k in (codes.CHOSEN, codes.QUIET)}, **doc["losses"]}
    rows = []
    for k, trace in doc["trace"].items():
        for n, matched in enumerate(trace, 1):
            rows.append(
                row(
                    LABELS[k],
                    n,
                    sum(v == 0 for v in matched),
                    sum(
                        0 < v < length
                        for v, length in zip(matched, targets, strict=True)
                    ),
                    sum(
                        v == length for v, length in zip(matched, targets, strict=True)
                    ),
                    sum(matched),
                )
            )
    return [
        "### Does training through the first error help?",
        "",
        f"We applied [four successive edits](ACTIVATIONS.md#does-training-through-the-first-error-conserve-more-skill) with the same total of 12,288 changes as the single update. Each row counts where greedy predictions first differed from the reference before that step on 60 training replies. Matched tokens count only the correct initial sequence, out of {sum(targets)} including stops. No check prompts contributed to the updates.",
        "",
        "| File | Before edit | Wrong start | Later error | Exact | Matched tokens |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Loss after export uses all reference tokens regardless of the training rule. The first column of scores measures the fit split. All other scores refer to the check split. The first-action section below measures unassisted generation.",
        "",
        "| File | Fit | Check | " + " | ".join(lessons.TASKS) + " |",
        "|---|" + "---:|" * 7,
        *(
            row(
                LABELS[k],
                f"{mean(v[0]['all']):.4f}",
                f"{mean(v[1]['all']):.4f}",
                *(
                    f"{mean(v[1]['all'][j : j + lessons.PER]):.4f}"
                    for j in range(0, lessons.COUNT, lessons.PER)
                ),
            )
            for k, v in scores.items()
        ),
        "",
        *uncertainty(scores, prefix.PREFIX, {k: LABELS[k] for k in scores}),
    ]


def starts():
    from collections import Counter

    import capacity_starts as replay

    counts, exact, positions = [], [], []
    fields = (
        "facts right",
        "facts other",
        "web right",
        "web other",
        "verdict",
        "joined right",
        "joined other",
        "case",
        "arity",
        "name",
        "month",
        "answer",
        "empty",
        "limit",
    )
    for k in m.ALL:
        if not replay.marker(k).exists():
            continue
        records, matches = replay.checked(k)
        replies = c.read(replay.marker(k))["data"][: len(records)]
        moves = Counter()
        for q, (text, _, done) in zip(g.panel(), replies, strict=True):
            if q["condition"] not in ("card", "neither"):
                continue
            names = q["others"]
            where = names.index(q["name"]) + 1 if q["name"] in names else 0
            months = [g.book.MONTHS[n] for n in names]
            if done and replay.separate(text) != text:
                choice = (
                    str(months.index(text[3:]) + 1) if text[3:] in months else "outside"
                )
            else:
                choice = "other"
            moves[where, choice] += 1
        for n, label in enumerate(("Absent", "First", "Second")):
            positions.append(
                row(
                    LABELS[k],
                    label,
                    *(moves[n, j] for j in ("1", "2", "outside", "other")),
                )
            )
        for label, subset in (
            ("All", records),
            *(
                (v.title(), [a for a in records if a[0] == v])
                for v in ("card", "neither", "reading")
            ),
        ):
            freq = Counter(a[1] for a in subset)
            if set(freq) - set(fields):
                raise ValueError("Unknown response category")
            counts.append(
                row(
                    LABELS[k],
                    label,
                    len(subset),
                    sum(a[2] for a in subset),
                    *(freq[v] for v in fields),
                )
            )
        for split, values in zip(("Fit", "Check"), matches, strict=True):
            group = [
                sum(values[i : i + lessons.PER])
                for i in range(0, len(values), lessons.PER)
            ]
            exact.append(row(LABELS[k], split, sum(values), sum(group[1:3]), *group))
    if not counts:
        return []
    return [
        "### Where do the first independent requests go wrong?",
        "",
        "We [replayed the first turns](ACTIVATIONS.md#do-the-earliest-mistakes-explain-the-apparent-improvement-in-command-loss) on the second catalog with the same 24-token limit. Matched counts replays with the same parsed action, argument and length as in the live search. An invalid reply has no stored argument in the live trial. Card and Reading are subsets of All. Card supplies the right card and requires a web search. Reading needs no call.",
        "",
        "Right indicates the relevant name or month, even if the call is unnecessary. Verdict means valid syntax, irrespective of accuracy. The final nine columns separate invalid responses and timeouts. Joined means WEB followed immediately by a YYYY-MM string without a space. It fails the original parser even when the date is right.",
        "",
        "| File | Cases | Total | Matched | Database right | Other name | Web right | Other month | Verdict | Joined right | Joined other | Unknown verb | Bad argument count | Unknown name | Unknown month | Bad verdict | Empty | Timeout |",
        "|---|---|" + "---:|" * 16,
        *counts,
        "",
        "With the measurement missing, which displayed date did the joined command contain? Absent means the requested card was missing too. The other rows give its position. Each row compares different questions, so this does not isolate an effect of order.",
        "",
        "| File | Requested card | Joined first date | Joined second date | Joined unlisted date | No joined date |",
        "|---|---|---:|---:|---:|---:|",
        *positions,
        "",
        "We then generated replies from the 60 fit and 60 check prompts with the exported files. Exact requires matching the entire reference reply after stripping outer whitespace and stopping within budget. Commands combine the 12 database and 12 web replies. All five skills have 12 examples each. These single responses do not measure multi-turn search success.",
        "",
        "| File | Split | Exact /60 | Commands /24 | "
        + " | ".join(lessons.TASKS)
        + " |",
        "|---|---|" + "---:|" * 7,
        *exact,
        "",
    ]


def lost_answers(doc, lost):
    """Account for both replies on each lost teacher success, excluding game calls."""
    records = [entry for _, batch in doc["calls"] for entry in batch][
        : len(doc["rows"])
    ]
    answers = {key: set() for key in lost}
    complete = correct = capped = 0
    for reply, (_, state) in zip(doc["rows"], records, strict=True):
        key = reply["uid"].rsplit("-", 1)[0]
        if key in answers:
            if reply["uid"] in answers[key]:
                raise ValueError("Repeated answer on lost pair")
            answers[key].add(reply["uid"])
            complete += reply["done"]
            correct += reply["correct"]
            capped += state == "limit"
    if any(len(group) != 2 for group in answers.values()):
        raise ValueError("Expected two distinct answers per lost pair")
    return 2 * len(lost), complete, correct, capped


def game_breakdown(records, layouts):
    """Separate protocol and ordering errors without changing any game scores."""
    from parcel_report import separators, stages

    count, first, two, closed, _, won = stages(records, layouts)
    grouped = {}
    for record, (keys, mapping, target) in zip(records, layouts, strict=True):
        moves = record["moves"]
        if not moves:
            continue
        first_key = moves[0]
        observed = mapping[keys.index(first_key)]
        history = f"Test {first_key} lit lamp {observed}.\n"
        prompt = c.live.pr.game_prompt(keys, history, target)
        grouped.setdefault(prompt, []).append(len(moves) == 2)
    failed = sum(not all(v) for v in grouped.values())
    split = sum(not all(v) and any(v) for v in grouped.values())
    relaxed = separators(records, layouts)
    final = ["–"] * 3
    if relaxed:
        _, strict, legal, _, extra, wrong = relaxed
        if (
            won != strict
            or legal > closed
            or closed - legal + wrong + extra + won != closed
        ):
            raise ValueError("Incomplete game partition")
        final = [closed - legal, wrong, extra]
    return [
        count,
        len(grouped),
        failed,
        split,
        count - first,
        first - two,
        two - closed,
        *final,
        won,
    ]


def game_rows(panel, bench, results, documents):
    layouts = bench.panel()[1]
    if len(layouts) != 12 or len({k for k, _, _ in layouts}) != 2:
        raise ValueError("Unexpected game panel")
    for key, scores in results.items():
        doc = documents[key] if key in documents else c.read(bench.marker(key))
        records = doc["games"]
        if (
            len(records) != 12
            or {g["uid"] for g in records if g["correct"]} != scores["wins"]
        ):
            raise ValueError("Game record mismatch")
        for i in (0, 6):
            group = layouts[i : i + 6]
            if len({k for k, _, _ in group}) != 1 or len({v for _, v, _ in group}) != 6:
                raise ValueError("Expected six permutations per button set")
            yield row(
                panel.title(),
                LABELS[key],
                1 + i // 6,
                *game_breakdown(records[i : i + 6], group),
            )


def reasoning():
    rows, compared, detail, games = [], [], [], []
    losses, stages, patterns = [], [], []
    for panel, bench in {**rec.ua.PANELS, "fresh": c.fresh}.items():
        if panel == "fresh":
            if not bench.marker("teacher").exists():
                continue
        elif not any(c.marker(k, panel).exists() for k in m.ALL):
            continue
        results = {
            k: rec.get(bench, panel, k) for k in REFS if bench.marker(k).exists()
        }
        documents = {}
        for k in m.ALL:
            if c.marker(k, panel).exists():
                results[k], documents[k] = c.checked(k, panel)
        t = results["teacher"]
        if panel in ("repeat", "fresh"):
            stages.extend(game_rows(panel, bench, results, documents))
            for key in results:
                doc = documents[key] if key in documents else c.read(bench.marker(key))
                counts = puzzle_errors.tally(bench.panel()[0], doc["rows"], t["pairs"])
                patterns.append(
                    row(
                        panel.title(),
                        LABELS[key],
                        counts["logic"],
                        counts["correct"],
                        counts["maximum"],
                        f"{counts['uniform']:.2f}",
                        *(
                            counts[k]
                            for k in (
                                "unique",
                                "unique_maximum",
                                "distinct",
                                "head",
                                "middle",
                                "tail",
                                "ordered",
                                "swapped",
                            )
                        ),
                    )
                )
        groups, kept = rec.matched(t, results)
        for trial, references in CONTROLS.items():
            if trial not in documents:
                continue
            for control in references:
                if control in kept and (lost := kept[control] - kept[trial]):
                    losses.append(
                        row(
                            panel.title(),
                            LABELS[trial],
                            LABELS[control],
                            len(lost),
                            *lost_answers(documents[trial], lost),
                        )
                    )
        games.extend(
            row(panel.title(), *counts)
            for counts in turnover(
                t["wins"], {k: v["wins"] for k, v in results.items()}
            )
        )
        for k, v in results.items():
            rows.append(
                row(
                    panel.title(),
                    LABELS[k],
                    len(v["pairs"]),
                    len(kept[k]),
                    len(t["pairs"] - kept[k]),
                    len(v["wins"]),
                    len(v["wins"] & t["wins"]),
                    f"{v['tokens']:,}",
                    f"{v['seconds']:.1f}",
                    f"{v['buffers']:,.1f}" if k != "teacher" else "–",
                )
            )
            for domain, target in t["groups"].items():
                detail.append(
                    row(
                        panel.title(),
                        LABELS[k],
                        domain,
                        len(target),
                        len(target & v["groups"][domain]),
                        len(target - v["groups"][domain]),
                    )
                )
            for leader in (
                joint.BASE,
                joint.JOINT,
                m.BEST,
                lessons.SEQ,
                codes.CHOSEN,
                prefix.PREFIX,
                ew.CONTRAST,
                eg.TARGET,
                eg.COMMON,
                wide.JOINT,
                *contrast.PAIRED,
                *contrast.DECISIONS,
                amplitude.PAIRED,
                *m.COVERAGE,
                *remap.ALIGNED,
                *(slots.key(n, "anchor") for n in slots.SIZES),
                *(consensus.key(n, "agree") for n in slots.SIZES),
                *(vote.key(n, "high") for n in slots.SIZES),
                *(channel_phase.key(layout, "paired") for layout in remap.TARGETS),
                routes.TARGET,
            ):
                if k in ("teacher", leader) or leader not in results:
                    continue
                if (
                    leader
                    in (
                        joint.BASE,
                        prefix.PREFIX,
                        ew.CONTRAST,
                        eg.TARGET,
                        eg.COMMON,
                        wide.JOINT,
                        *contrast.PAIRED,
                        *contrast.DECISIONS,
                        amplitude.PAIRED,
                        *m.COVERAGE,
                        *remap.ALIGNED,
                        *(slots.key(n, "anchor") for n in slots.SIZES),
                        *(consensus.key(n, "agree") for n in slots.SIZES),
                        *(vote.key(n, "high") for n in slots.SIZES),
                        *(
                            channel_phase.key(layout, "paired")
                            for layout in remap.TARGETS
                        ),
                        routes.TARGET,
                    )
                    and k not in CONTROLS[leader]
                ):
                    continue
                compared.append(
                    row(
                        panel.title(),
                        LABELS[leader],
                        LABELS[k],
                        *rec.comparison(groups, kept[k], kept[leader]),
                    )
                )
    if not rows:
        return []
    return [
        "### Did the smaller physical files retain reasoning and games?",
        "",
        "The development panels are Main with 112 question pairs and 24 games and Repeat with 56 pairs and 12 games. Fresh has 56 further pairs and 12 games held out from selection. Every model gets 768 tokens per question or turn. Kept counts solved teacher pairs with both answers correct. Retained wins count the teacher's games won by this deployment. Tokens cover questions. Batched time includes games and excludes model loading. Buffers are server allocations.",
        "",
        "| Panel | File | Pairs | Kept | Lost | Wins | Retained wins | Tokens | Seconds | MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Gains and losses compare each candidate with the named reference on the teacher's successes. The exploratory 95% interval resamples pairs within skill.",
        "",
        "| Panel | Candidate | Reference | Reference kept | Candidate kept | Both | Gained | Lost | Net | 95% interval |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        *compared,
        "",
        *(
            [
                "For each teacher pair that the reference solved and the candidate lost, we checked both candidate answers. Reaching the thinking limit still leaves space for a final answer. The last column can overlap with completed replies. Game turns are excluded.",
                "",
                "| Panel | Candidate | Reference | Lost pairs | Replies | Completed | Correct | Hit thinking limit |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *losses,
                "",
            ]
            if losses
            else []
        ),
        *(
            [
                "For games the last four columns partition the teacher's wins into those shared by both students, those gained or lost by the candidate and those missed by both.",
                "",
                "| Panel | Candidate | Reference | Teacher wins | Both | Gained | Lost | Neither |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *games,
                "",
            ]
            if games
            else []
        ),
        *(
            [
                "### Which game actions failed?",
                "",
                "Each set uses one button alphabet and all six hidden assignments. The requested order is hidden until after two legal tests. Second prompts counts distinct inputs after one test. Failed counts those with a rejected or unfinished second move at least once. Mixed counts inputs with both a failure and a legal move. Repeated inputs limit how many independent decisions these games measure.",
                "",
                "From No first to Wins, each game counts once. No second means the model completed one legal test. Cut off means an unfinished final reply. Invalid means the completed reply still fails to give each button once after allowing spaces or commas. Wrong order and Separators distinguish a wrong permutation from a correct one rejected only for those extra characters. Only exact wins count. A dash means that earlier runs did not save the final text.",
                "",
                "| Panel | File | Set | Games | Second prompts | Failed | Mixed | No first | No second | Cut off | Invalid | Wrong order | Separators | Wins |",
                "|---|---|" + "---:|" * 12,
                *stages,
                "",
                "### Do the compressed students make the same puzzle mistakes?",
                "",
                "These [predictions](ACTIVATIONS.md#which-wrong-rules-recur-before-compression) were frozen for the intact student on Fresh. The other rows are exploratory. Count individual replies only in pairs solved by the teacher. In logic, Most counts names satisfying the most statements, including ties. Chance is its expected count under uniform guessing. Unique counts questions with just one maximizer. Picked counts answers giving that name on this subset.",
                "",
                "Letters excludes puzzles whose middle and tail coincide. Head, Middle and Tail give positional matches in three-character replies. Ordered requires all three letters in the requested order. Swapped requires all three in the order of the clues. Incomplete and invalid replies remain in the denominators.",
                "",
                "| Panel | File | Logic | Correct | Most | Chance | Unique | Picked | Letters | Head | Middle | Tail | Ordered | Swapped |",
                "|---|---|" + "---:|" * 12,
                *patterns,
                "",
                "### Which reasoning skills survived the channel edits?",
                "",
            ]
            if stages
            else []
        ),
        "| Panel | File | Skill | Teacher | Kept | Lost |",
        "|---|---|---|---:|---:|---:|",
        *detail,
        "",
    ]


def unrelated_month(rows, panel, catalog):
    """Match the same question and card layout before and after one distractor line."""
    cases = {
        (q["name"], q["above"], q["condition"]): (q, record)
        for q, record in zip(panel, rows, strict=True)
        if q["condition"] in ("card", "mismatch")
    }
    before = after = both = answered = copied = 0
    for name in g.book.TOPICS:
        for above in (True, False):
            (a, base), (b, changed) = [
                cases[name, above, kind] for kind in ("card", "mismatch")
            ]
            system, text = g.render(b, [], catalog)
            line = g.e.source_text(catalog, "web", b["observation"], g.book) + "\n"
            if (
                a["uid"] != base["uid"]
                or b["uid"] != changed["uid"]
                or a["month"] != b["month"]
                or b["observation"] == b["month"]
                or text.count(line) != 1
                or (system, text.replace(line, "")) != g.render(a, [], catalog)
            ):
                raise ValueError("Unmatched observation control")
            action = changed["actions"][0]
            target = ["web", a["month"]]
            old = base["actions"][0][:2] == target
            new = action[:2] == target
            before += old
            after += new
            both += old and new
            if old and action[0] == "answer":
                answered += 1
                _, number, value = action[1].split()
                copied += (
                    number == b["card"]
                    and float(value) == catalog[b["observation"]]["magnitude"]
                )
    return [before, after, both, before - both, after - both, answered, copied]


def after_web(scores, rows, teacher, panel, catalog, condition="card"):
    """Distinguish source choice, copying and comparison on identical card cases."""
    if condition not in ("card", "mismatch"):
        raise ValueError("Expected a condition requiring a web request")
    first = set()
    more = invalid = yes = no = copied = right = 0
    for q, record in zip(panel, rows, strict=True):
        key = (q["name"], q["condition"], q["above"])
        if q["condition"] != condition or key not in scores["first"]:
            continue
        actions = record["actions"]
        if actions[0][:2] != ["web", q["month"]] or q["uid"] != record["uid"]:
            raise ValueError("Changed right-month history")
        first.add(key)
        kind, text, _ = actions[1]
        if kind in ("facts", "web"):
            more += 1
        elif kind == "answer":
            verdict, number, value = text.split()
            yes += verdict == "YES"
            no += verdict == "NO"
            evidence = (
                number == q["card"] and float(value) == catalog[q["month"]]["magnitude"]
            )
            copied += evidence
            right += evidence and verdict == g.e.target(q, catalog)
        else:
            invalid += 1
    wins = first & scores["minimal"]
    if right != len(wins) or yes + no + more + invalid != len(first):
        raise ValueError("Continuation counts disagree with strict score")
    return [
        len(first),
        len(first & teacher["first"]),
        more,
        invalid,
        yes,
        no,
        copied,
        right,
        len(wins & teacher["minimal"]),
    ]


def tools():
    import record_pairs
    from rule_retention import first_actions

    rows, actions, compared, paired = [], [], [], []
    next_turn, unrelated, distracted = [], [], []
    records = []
    transfer_rows = []
    for mode, limit in c.TOOLS.items():
        present = any(c.marker(k, mode).exists() for k in m.ALL)
        if not present and not g.marker("teacher", mode).exists():
            continue
        panel = g.panel()
        catalog = c.read(g.h.x.h.SNAPSHOT)
        target, log = g.checked_run("teacher", mode)
        unrelated.append(
            row(
                limit,
                LABELS["teacher"],
                *unrelated_month(log["rows"], panel, catalog),
            )
        )
        if not present:
            records.extend(
                record_pairs.compare(mode, limit, panel, (target, log["rows"]), {})
            )
            continue
        deployments = {
            k: c.checked(k, mode) for k in m.ALL if c.marker(k, mode).exists()
        }
        transfer_rows.extend(remap.tool_table(deployments, mode))
        records.extend(
            record_pairs.compare(mode, limit, panel, (target, log["rows"]), deployments)
        )
        for key, source, metric in (("first", g.t, "tools"), ("second", g, "minimal")):
            panel = g.t.task.panel() if key == "first" else g.panel()
            required = {q["condition"]: q["need"] for q in panel}
            if key == "second":
                histories = [("teacher", target, log["rows"])]
                for trial in (
                    codes.BASE,
                    *m.LEVELS,
                    *m.PREFIX,
                    *m.MATCH,
                    *m.GAIN,
                    *m.ROUTES,
                    *m.CONTRAST,
                    *m.TIMING,
                    *m.FEEDBACK,
                    *m.SOURCE_INPUTS,
                    *m.COVERAGE,
                    *m.DECISION,
                    *m.AMPLITUDE,
                    *m.TRANSFER,
                    *m.PHASE,
                    *m.SLOTS,
                    *m.CONSENSUS,
                    *m.VOTE,
                    *m.VERBS,
                    *m.RECORD,
                    *m.RETURN,
                ):
                    if trial in deployments:
                        scores, doc = deployments[trial]
                        events = doc[key]["rows"]
                        histories.append((trial, scores[key], events))
                        unrelated.append(
                            row(
                                limit,
                                LABELS[trial],
                                *unrelated_month(events, panel, catalog),
                            )
                        )
                for trial, outcomes, events in histories:
                    for group, output in (
                        ("card", next_turn),
                        ("mismatch", distracted),
                    ):
                        output.append(
                            row(
                                limit,
                                LABELS[trial],
                                *after_web(
                                    outcomes, events, target, panel, catalog, group
                                ),
                            )
                        )
            opts = {"keep_reading": True} if key == "first" else {}
            ref = source.checked("teacher", mode, **opts)[0]
            for field, kind in ((metric, "Search"), ("reading", "Read")):
                successes = {k: v[0][key][field] for k, v in deployments.items()}
                if wide.JOINT in deployments and source.marker(cross.HI, mode).exists():
                    successes[cross.HI] = source.checked(cross.HI, mode, **opts)[0][
                        field
                    ]
                compared.extend(
                    row(limit, key.title(), kind, *counts)
                    for counts in turnover(ref[field], successes)
                )
            for k, label in LABELS.items():
                if k in deployments:
                    scores, doc = deployments[k]
                    data = scores[key]
                    if key == "second":
                        actions.append(
                            row(
                                limit,
                                label,
                                *first_actions(g.panel(), doc[key]["rows"], data),
                            )
                        )
                    seconds = f"{doc[key]['seconds']:.1f}"
                    memory = f"{sum(doc['buffers'].values()):,.1f}"
                elif k in REFS and (k == "teacher" or source.marker(k, mode).exists()):
                    data = ref if k == "teacher" else source.checked(k, mode, **opts)[0]
                    seconds = memory = "–"
                else:
                    continue
                if k == "teacher" or k in (
                    codes.BASE,
                    *m.LEVELS,
                    *m.PREFIX,
                    *m.MATCH,
                    *m.GAIN,
                    *m.ROUTES,
                    *m.CONTRAST,
                    *m.TIMING,
                    *m.FEEDBACK,
                    *m.SOURCE_INPUTS,
                    *m.COVERAGE,
                    *m.DECISION,
                    *m.AMPLITUDE,
                    *m.TRANSFER,
                    *m.PHASE,
                    *m.SLOTS,
                    *m.CONSENSUS,
                    *m.VOTE,
                    *m.VERBS,
                    *m.RECORD,
                    *m.RETURN,
                ):
                    paired.append(
                        row(
                            limit,
                            key.title(),
                            label,
                            *(
                                sum(
                                    required[condition] == request
                                    for _, condition, _ in data[metric]
                                )
                                for request in ("catalog", "web", "both")
                            ),
                            len(data["pairs"]),
                            len(data["pairs"] & ref["pairs"]),
                        )
                    )
                for field, kind in ((metric, "Search"), ("reading", "Read")):
                    rows.append(
                        row(
                            limit,
                            key.title(),
                            label,
                            kind,
                            len(data[field]),
                            len(ref[field]),
                            len(ref[field] & data[field]),
                            len(ref[field] - data[field]),
                            seconds,
                            memory,
                        )
                    )
    if not rows:
        return []
    return [
        "### Can the smaller physical files still use tools?",
        "",
        "Search requires a correct final decision and the shortest sufficient set of MCP requests. Read supplies the evidence. The first and second catalogs contain 72 and 120 searches, plus 24 reading cases each. The local server replays the same frozen evidence for all models. Batched time covers both types of question within a catalog and excludes loading. Resource columns here cover the new deployments.",
        "",
        "| Tokens | Catalog | File | Task | Solved | Teacher | Kept | Lost | Seconds | MiB |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *transfer_rows,
        "For the direct weight edits, the next three columns count successful searches by the evidence that had to be retrieved. Both sources requires a database request followed by a web request. A pair requires correct searches for both comparison directions with the same exhibit and evidence. Shared pairs also succeeded in both directions for the teacher.",
        "",
        "| Tokens | Catalog | File | Database only | Web only | Both sources | Pairs | Shared pairs |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
        *paired,
        "",
        "The first four action columns cover 24 second-catalog cases with the right card and a missing measurement. Right month is a subset of valid web calls. The last two columns count web calls on 24 cases each with the right card paired with either an unrelated month or the correct measurement.",
        "",
        "| Tokens | File | Web | Right month | Answer | Other | Unrelated month web | Supplied web |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
        *actions,
        "",
        "Among those 24 card cases, the following rows condition on a valid first call for the correct month. Shared calls count the same requests made by the teacher. We divide the next actions into another lookup, an invalid or unfinished reply, YES and NO. Copied requires a verdict with both the correct card number and returned value. Correct also requires the right comparison. Shared wins also succeeded for the teacher. No parser changes apply.",
        "",
        "| Tokens | File | Right month | Shared calls | More lookups | Invalid | YES | NO | Copied | Correct | Shared wins |",
        "|---:|---|" + "---:|" * 9,
        *next_turn,
        "",
        "We matched 24 requests for the same card by adding one observation from an unrelated month. Removing that line must restore the original prompt exactly. Both prompts require the same valid WEB command. Lost and gained count changes in correct initial requests. Of the losses, Answered counts immediate verdicts. Copied counts those verdicts that used the requested card number and the unrelated observation's value. These figures are diagnostic and carry no search credit.",
        "",
        "| Tokens | File | Card alone | Extra observation | Both | Lost | Gained | Answered | Copied |",
        "|---:|---|" + "---:|" * 7,
        *unrelated,
        "",
        "The next table follows those extra-observation prompts after a correct request. Copied requires both the requested card number and the newly returned value. Correct includes the verdict. More lookups fail the shortest-search test.",
        "",
        "| Tokens | File | Right month | Shared calls | More lookups | Invalid | YES | NO | Copied | Correct | Shared wins |",
        "|---:|---|" + "---:|" * 9,
        *distracted,
        "",
        *(
            [
                "For each comparison we count only the teacher's successful decisions. Both and Neither count agreements between the two deployments. Gained counts successes unique to the candidate and Lost counts those unique to the reference.",
                "",
                "| Tokens | Catalog | Task | Candidate | Reference | Teacher | Both | Gained | Lost | Neither |",
                "|---:|---|---|---|---|---:|---:|---:|---:|---:|",
                *compared,
                "",
            ]
            if compared
            else []
        ),
        *record_pairs.report(records),
    ]


def report():
    if not m.DONE.exists():
        return []
    return (
        internal(m.checked())
        + projections()
        + interactions()
        + contrasts()
        + propagated()
        + source_input.report()
        + crossed_inputs()
        + coverage.report()
        + decision.report()
        + amplitude.report()
        + gain_comparisons()
        + channel_rounding.report()
        + channel_drift.report()
        + remap.report()
        + channel_phase.report()
        + slot_report.report()
        + consensus.report()
        + channel_geometry.report()
        + vote.report()
        + replies()
        + levels()
        + prefixes()
        + evidence_match_report.report()
        + starts()
        + card_orders()
        + native_budgets()
        + continuations()
        + reasoning()
        + tools()
    )
