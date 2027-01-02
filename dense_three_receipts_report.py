"""Full-vocabulary answers, independent teacher references, and causal transfer fidelity."""

import re

import dense_three_receipts_disconnect as width
import dense_three_receipts_source as original
import dense_three_receipts_supervised as supervised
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
    for m in (t, supervised.stage()):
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
        for m in (t, supervised.stage()):
            if not m.marker(dev, t.RESTORE).is_file():
                continue
            m.checked(dev, t.RESTORE)
            for a in m.arms(dev)[:-1]:
                for s, data in m.checked(dev, a).items():
                    key = dev, a, s
                    if key in results and results[key][:5] != data[:5]:
                        raise ValueError("Baseline drift")
                    results.setdefault(key, data)
    return results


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
    ]
