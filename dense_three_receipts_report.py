"""Full-vocabulary answers, independent teacher references, and causal transfer fidelity."""

import random
import re

import dense_three_receipts_channels as channels
import dense_three_receipts_disconnect as width
import dense_three_receipts_position_trial as layout
import dense_three_receipts_query as refit
import dense_three_receipts_retrieve as retrieval
import dense_three_receipts_source as original
import dense_three_receipts_supervised as supervised
import dense_three_receipts_swap as swap
from dense_channel_report import table
from followups import row

t = supervised.t
q, fit = t.q, t.fit
TITLE = "**Can the shortened model generate an unseen code and use it?**"
ANCHOR = "can-the-shortened-model-generate-an-unseen-code-and-use-it"


def milestones():
    yield fit.DONE
    yield supervised.fit.DONE
    for model in t.n.MODELS:
        for a in width.ORDER:
            yield width.stage(model).marker(t.GPU, a)
    yield retrieval.fit.DONE
    yield swap.DONE
    yield channels.DONE
    yield layout.pos.DONE
    for dev in t.BACKENDS:
        for arm in layout.stage().arms(dev):
            yield layout.stage().marker(dev, arm)
    for form in layout.p.TEST:
        for mode in q.p.ref.MODES:
            yield layout.p.study().reference(form).marker(mode)
    for m in (t, supervised.stage(), retrieval.stage(), refit.stage()):
        for device in t.BACKENDS:
            for a in m.arms(device):
                yield m.marker(device, a)
    for s in q.TEST:
        yield original.stage(s).marker(original.DIRECT)
        for mode in q.p.ref.MODES:
            yield q.reference(s).marker(mode)


def sets(scores, kind):
    right = {(i, j) for (k, i, j), (_, r) in scores.items() if k == kind and r}
    return right, {i for i, j in right if j == 0 and (i, 1) in right}


def summary(result):
    scores, starts, follow = result[:3]
    return (
        len(starts),
        sum(not text.strip() for text, _, _ in starts),
        sum(not stop for _, _, stop in starts),
        sum(
            bool(stop and re.fullmatch("[0-9]{3}", text.strip()))
            for text, _, stop in starts
        ),
        len(follow),
        *(len(sets(scores, k)[0]) for k in q.TASKS),
        sum(len(sets(scores, k)[1]) for k in q.TASKS),
    )


def matched(s, left, right):
    x, y = left[s], right[s]
    count = len(x[1])
    if len(y[1]) != count or x[3][:count] != y[3][:count]:
        raise ValueError("Unmatched first turns")
    pairs = list(zip(x[4][:count], y[4][:count], strict=True))
    return (
        count,
        sum(a[0][0] == b[0][0] for a, b in pairs),
        sum(a == b for a, b in pairs),
    )


def records():
    results = {}
    for s in q.TEST:
        first = original.stage(s)
        if first.marker(original.DIRECT).is_file():
            results["3B", "original", s] = first.checked(original.DIRECT)
        teacher = q.reference(s)
        for mode in q.p.ref.MODES:
            if teacher.marker(mode).is_file():
                results["120B", mode, s] = teacher.checked(mode)
    for dev in t.BACKENDS:
        for m, reader in (
            (t, t),
            (supervised.stage(), supervised.stage()),
            (retrieval.stage(), retrieval),
            (refit.stage(), refit),
        ):
            if not m.marker(dev, t.RESTORE).is_file():
                continue
            reader.checked(dev, t.RESTORE)
            for a in m.arms(dev)[:-1]:
                for s, data in reader.checked(dev, a).items():
                    key = dev, a, s
                    if key in results and results[key][:5] != data[:5]:
                        raise ValueError("Baseline drift")
                    results.setdefault(key, data)
    return results


def pair_retention(data, device, a, ref, kind):
    """A pair requires two correct decisions under each wording, with earned observations."""

    def common(d, arm):
        return set.intersection(*(sets(data[d, arm, s][0], kind)[1] for s in q.TEST))

    wins = common(device, a)
    target = common("120B", ref)
    if device == t.CPU:
        target = {i for i in target if i < t.SAMPLE}
    return len(target), len(target & wins), len(target - wins), len(wins - target)


def selection_counts(cases, replies, kind):
    """Identify a fixed choice even when it scores half of a balanced test."""
    if kind not in (q.ROUTE, q.READ, q.CALL):
        raise ValueError("Need a two-choice opening")
    grouped = {}
    for case, reply in zip(cases, replies, strict=True):
        if case.kind == kind:
            grouped.setdefault(case.pair, []).append((case, reply))
    first = second = outside = same = both = 0
    for items in grouped.values():
        if len(items) != 2 or {v.side for v, _ in items} != {0, 1}:
            raise ValueError("Expected opposing decisions")
        codes = {v.key or v.target for v, _ in items}
        if len(codes) != 2:
            raise ValueError("Need two distinct options")
        order = None
        answers = []
        for case, reply in items:
            positions = sorted(codes, key=case.prompt[1].index)
            if order is not None and order != positions:
                raise ValueError("Within-pair order changed")
            order = positions
            if q.hit(reply, order[0]):
                first += 1
            elif q.hit(reply, order[1]):
                second += 1
            else:
                outside += 1
            answers.append(reply[0].strip() if reply[2] else None)
        same += answers[0] == answers[1] and answers[0] in codes
        both += all(q.hit(reply, v.key or v.target) for v, reply in items)
    return first, second, outside, same, both


def memory_tables(data):
    f = retrieval.fit
    if not f.DONE.is_file():
        return []
    counts = f.checked()["counts"]
    changes, pairs, choices = [], [], []
    for (d, a, s), x in data.items():
        if d in ("120B", "3B") or (d == t.GPU and a in (*f.ARMS, *refit.fit.ARMS)):
            for kind in (q.ROUTE, q.READ, q.CALL):
                choices.append(
                    row(d, a, s, kind, *selection_counts(q.panel(s), x[1], kind))
                )
    for d in t.BACKENDS:
        if (d, f.LATE, q.SHIFT) not in data:
            continue
        for a, b in (
            (supervised.fit.UNIT, f.LATE),
            (f.EARLY, f.LATE),
            (f.LATE, f.CARRY),
            (f.CARRY, f.MEAN),
            (f.CARRY, f.ROLL),
            *((f.LATE, edit) for edit in refit.fit.ARMS),
        ):
            for s in q.TEST:
                if (d, a, s) not in data or (d, b, s) not in data:
                    continue
                before, after = data[d, a, s], data[d, b, s]
                starts, first, entire = matched(s, {s: before}, {s: after})
                old = {k for k, (_, ok) in before[0].items() if ok}
                new = {k for k, (_, ok) in after[0].items() if ok}
                changes.append(
                    row(
                        d,
                        s,
                        a,
                        b,
                        starts,
                        starts - first,
                        starts - entire,
                        len(old & new),
                        len(new - old),
                        len(old - new),
                    )
                )
    for d, a, s in data:
        if d == "120B" or s != q.SHIFT or (d, a, q.FRESH) not in data:
            continue
        for ref in q.p.ref.MODES:
            if not all(("120B", ref, form) in data for form in q.TEST):
                continue
            for kind in q.TASKS:
                pairs.append(
                    row(d, a, ref, kind, *pair_retention(data, d, a, ref, kind))
                )
    return [
        "**Can the student retrieve an answer from its own prompt?** [Protocol](ACTIVATIONS.md#can-the-student-retrieve-an-answer-from-its-own-prompt).",
        "",
        '<a id="can-the-student-retrieve-an-answer-from-its-own-prompt"></a>',
        "",
        "Training counts measure whether attention peaked on the correct source position, given earlier correct tokens. Each column has 200 opportunities. Free generation results and costs appear above.",
        "",
        *table(
            "Keys/First/Second/Third/Stop",
            [row(a, *counts[a]) for a in (f.EARLY, f.LATE)],
            1,
        ),
        "Early and late read positions at blocks five and ten. Carry adds a preference for the next position. Mean replaces the initial query with a fixed training average. Rotate shifts the token values by one place in the prompt. Both controls keep the carry rule. Token changes refer to the opening reply. Kept, gained and lost count complete decisions.",
        "",
        *table(
            "Device/Wording/Before/After/Starts/First changed/Any changed/Kept/Gained/Lost",
            changes,
            4,
        ),
        "The next table requires four correct decisions per pair across two wordings. Both steps must succeed for each interactive decision. CPU covers only three families. Extra counts pairs the student alone solved under this criterion.",
        "",
        *table("Device/Weights/Teacher/Skill/Teacher pairs/Kept/Lost/Extra", pairs, 4),
        "Opening choices on the full panel. First and second refer to the order of the two relevant numbers in the prompt. Outside includes every other reply and unfinished generation. Same counts pairs where the model picked the same one of these numbers twice. Both requires the correct number on each side. Request rows score only register selection before receiving an observation.",
        "",
        *table(
            "Device/Weights/Wording/Skill/First/Second/Outside/Same/Both", choices, 4
        ),
        *swap_tables(),
        *channel_tables(),
        *order_tables(),
    ]


def order_change(left, right):
    size = layout.p.SIZE
    if not (left | right) <= set(range(size)):
        raise ValueError("Unmatched order families")
    differences = [int(i in right) - int(i in left) for i in range(size)]
    rng = random.Random(315209)
    draws = sorted(sum(rng.choices(differences, k=size)) for _ in range(1000))
    return (
        len(left & right),
        len(right - left),
        len(left - right),
        sum(differences),
        draws[24],
        draws[974],
    )


def order_tables():
    if not layout.pos.DONE.is_file():
        return []
    rows = [
        row(*values[:-4], *(f"{x:.4f}" for x in values[-4:]))
        for values in layout.pos.checked()
    ]
    p = layout.p
    m = layout.stage()
    answers, shared, cost, changes, edits = [], [], [], [], []
    refs = {}
    observations = {}
    for form in p.TEST:
        teacher = p.study().reference(form)
        for mode in q.p.ref.MODES:
            if teacher.marker(mode).is_file():
                refs[mode, form] = teacher.checked(mode)
                observations["120B", mode, form] = refs[mode, form]
    for dev in t.BACKENDS:
        if not m.marker(dev, t.RESTORE).is_file():
            continue
        layout.checked(dev, t.RESTORE)
        for a in m.arms(dev)[:-1]:
            for form, x in layout.checked(dev, a).items():
                observations[dev, a, form] = x
                cost.append(row(dev, a, form, *m.cost(a), f"{x[5]:.3f}", f"{x[6]:.1f}"))
    for (dev, a, form), x in observations.items():
        right, pairs = sets(x[0], q.ROUTE)
        answers.append(
            row(dev, a, form, len(x[1]), summary(x)[3], len(right), len(pairs))
        )
        for before, after in p.PAIRS:
            if form == after and (dev, a, before) in observations:
                prior = sets(observations[dev, a, before][0], q.ROUTE)[1]
                changes.append(row(dev, a, after, *order_change(prior, pairs)))
        if dev == "120B":
            continue
        if a != retrieval.fit.LATE:
            original = sets(observations[dev, retrieval.fit.LATE, form][0], q.ROUTE)[1]
            edits.append(row(dev, a, form, *order_change(original, pairs)))
        for mode in q.p.ref.MODES:
            if (mode, form) in refs:
                good, both = sets(refs[mode, form][0], q.ROUTE)
                shared.append(
                    row(
                        dev,
                        a,
                        form,
                        mode,
                        len(good),
                        len(good & right),
                        len(good - right),
                        len(right - good),
                        len(both),
                        len(both & pairs),
                    )
                )
    return [
        "**Does the order of question and evidence change which activation matters?** [Protocol](ACTIVATIONS.md#does-the-order-of-question-and-evidence-change-which-activation-matters).",
        "",
        '<a id="does-the-order-of-question-and-evidence-change-which-activation-matters"></a>',
        "",
        "These are independent cases. Each wording uses the same 24 pairs. Right counts correct source positions among 48 requests. Eligible pairs selected both positions correctly. Query, keys, preceding and joint count eligible pairs that reversed in both directions after each swap. Advantage compares the source-key effect with the query effect on all pairs. Change compares question first to list first in the same wording. The baseline row is zero by construction.",
        "",
        *table(
            "Weights/Order/Right/Eligible/Query/Keys/Preceding/Joint/Advantage/Change/Lower/Upper",
            rows,
            2,
        ),
        "Independent generation uses all 48 requests per condition, with each model choosing and terminating the full code. Student results require the final rollback. Teacher overlap requires a completed reference for the same wording and order.",
        "",
        *table("Device/Weights/Order/Starts/Three digits/Right/Pairs", answers, 3),
        "Changes refer to complete pairs after moving the question first. Limits on the net change resample the same 24 paired families 1,000 times.",
        "",
        *table("Device/Weights/Order/Kept/Gained/Lost/Net/Lower/Upper", changes, 3),
        "The following comparison holds question order fixed and changes the query weights. Counts are relative to the original late attention file on the same device.",
        "",
        *table("Device/Edit/Order/Kept/Gained/Lost/Net/Lower/Upper", edits, 3),
        *table(
            "Device/Weights/Order/Teacher/Right/Kept/Lost/Extra/Teacher pairs/Kept pairs",
            shared,
            4,
        ),
        *table("Device/Weights/Order/Parameters/Bytes/Seconds/RSS MiB", cost, 3),
    ]


def channel_tables():
    if not channels.DONE.is_file():
        return []
    rows = [
        row(*values[:-3], *(f"{x:.4f}" for x in values[-3:]))
        for values in channels.checked()
    ]
    return [
        "For pairs that selected both register positions correctly, we switched only the projected query, only the two source keys, the preceding keys as a control, or the query and source keys together. Each count requires redirection in both directions. The last three columns include all pairs and compare swapping the source keys with swapping the preceding keys.",
        "",
        *table(
            "Weights/Wording/Skill/Eligible/Query/Keys/Preceding/Joint/Margin/Lower/Upper",
            rows,
            3,
        ),
    ]


def swap_tables():
    if not swap.DONE.is_file():
        return []
    rows = [
        row(*values[:-3], *(f"{x:.4f}" for x in values[-3:]))
        for values in swap.checked()
    ]
    return [
        "**Does a change of question redirect attention?** [Protocol](ACTIVATIONS.md#does-a-change-of-question-redirect-attention).",
        "",
        '<a id="does-a-change-of-question-redirect-attention"></a>',
        "",
        "These are attention peaks at the opening step, measured on CPU traces. Right and pairs refer to the correct first source position with the original question. Swap and unrelated count selections of the opposite position with the paired query or a query from a different family. For copying the position stays the same. Both counts correct selections before and after the paired swap. Complete requires both directions in a pair. The margin measures the shift toward the opposite position compared with an unrelated query. Limits resample whole pairs.",
        "",
        *table(
            "Weights/Wording/Skill/Cases/Right/Pairs/Swap/Unrelated/Both/Complete/Margin/Lower/Upper",
            rows,
            3,
        ),
    ]


def report():
    if not fit.DONE.is_file():
        return []
    details = fit.checked()
    rows = [row(a, f"{x:.5f}") for a, x in details["cosine"].items()]
    measures = []
    resources = []
    reference = []
    controls = []
    retained = []
    swaps = []
    data = records()
    for model in t.n.MODELS:
        if not width.stage(model).marker(t.GPU, width.RESTORE).is_file():
            continue
        width.checked(model, width.RESTORE)
        for a in width.ORDER[:-1]:
            for s, result in width.checked(model, a).items():
                controls.append(row(model, a, s, *summary(result)))
    for (device, a, s), result in data.items():
        measures.append(row(device, a, s, *summary(result)))
        baseline = data.get(("3B", "original", s))
        if device == t.GPU and baseline is not None:
            if result[0].keys() != baseline[0].keys():
                raise ValueError("Mismatched 3B problems")
            old = {k for k, (_, ok) in baseline[0].items() if ok}
            new = {k for k, (_, ok) in result[0].items() if ok}
            retained.append(
                row(a, s, len(old), len(old & new), len(old - new), len(new - old))
            )
        if device in t.BACKENDS:
            m = supervised.stage() if a in supervised.fit.ARMS else t
            if a in retrieval.fit.ARMS:
                m = retrieval.stage()
            if a in refit.fit.ARMS:
                m = refit.stage()
            resources.append(
                row(
                    device,
                    a,
                    s,
                    *m.cost(a),
                    len(result[1]) + len(result[2]),
                    f"{result[5]:.3f}",
                    f"{result[6]:.1f}",
                )
            )
        if device == "120B":
            continue
        for ref in q.p.ref.MODES:
            teacher = data.get(("120B", ref, s))
            if teacher is None:
                continue
            for kind in q.TASKS:
                wins, both = sets(result[0], kind)
                good, pairs = sets(teacher[0], kind)
                if device == t.CPU:
                    good = {v for v in good if v[0] < t.SAMPLE}
                    pairs = {i for i in pairs if i < t.SAMPLE}
                reference.append(
                    row(
                        device,
                        a,
                        s,
                        ref,
                        kind,
                        len(good),
                        len(wins & good),
                        len(good - wins),
                        len(wins - good),
                        len(pairs),
                        len(pairs & both),
                    )
                )
    for device in t.BACKENDS:
        if not t.marker(device, t.RESTORE).is_file():
            continue
        for s in q.TEST:
            for a, b in (
                (t.SWAP, t.SHORT),
                (t.LONG, t.SHORT),
                (t.LONG, fit.FULL),
                (t.LONG, t.RESTORE),
            ):
                swaps.append(
                    row(
                        device,
                        s,
                        a,
                        b,
                        *matched(s, t.checked(device, a), t.checked(device, b)),
                    )
                )
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Calibration on known continuations. The first three steps are digits and the fourth is the stop. Right counts unconstrained next-token predictions when the model has the correct earlier tokens. Cosine measures how closely an edited eleventh state matches the fifteenth on five families omitted from fitting this diagnostic. The deployment fits use all twenty training families.",
        "",
        *table("Step/Targets/Right", [row(*v) for v in details["steps"]], 0),
        *table("Correction/Mean cosine", rows, 1),
        "Each open test covers copying, routing, reading and requesting a record. The small CPU pilot uses three of the 24 test families per wording. Each family contributes two decisions per skill. The GPU and reference models see all 24. Empty, unfinished and three-digit counts refer to initial replies. Open counts earned observations. Request requires the correct request and a correct final answer. The total pair count requires both decisions right within a skill.",
        "",
        *table(
            "Device/Weights/Wording/Starts/Empty/Unfinished/Three digits/Open/Copy/Route/Read/Request/Pairs",
            measures,
            3,
        ),
        "The original 3B model is the reference for the next table. Each row compares the same decisions under one wording. Extra counts cases only the compact model solved.",
        "",
        *table("Weights/Wording/3B right/Kept/Lost/Extra", retained, 2),
        "At 15 blocks, intact precedes the last width reduction and joint64 follows it. Both use the full vocabulary. We disconnected the adapter in memory, then reconnected it and checked every generated token against the initial run.",
        "",
        *table(
            "Model/Adapter/Wording/Starts/Empty/Unfinished/Three digits/Open/Copy/Route/Read/Request/Pairs",
            controls,
            3,
        ),
        "A swap puts block 11 in place of the last state of the full 15-block model at every decoding step. First compares the first token. Entire requires the same generated token sequence on the first turn. Each model was reopened and rolled back before inclusion.",
        "",
        *table("Device/Wording/First model/Second model/Starts/First/Entire", swaps, 4),
        "Costs exclude the old nine-action head. Seconds include repeated prompts in the decoding loop. Peak RSS excludes separate device allocations. Turn counts exclude repeats and include earned follow-ups.",
        "",
        *table(
            "Device/Weights/Wording/Parameters/Bytes/Turns/Seconds/RSS MiB",
            resources,
            3,
        ),
        *table(
            "Device/Weights/Wording/Teacher/Skill/Teacher right/Kept/Lost/Extra/Teacher pairs/Kept pairs",
            reference,
            5,
        ),
        *memory_tables(data),
    ]
