"""Aggregate only matched changes, independent outcomes and deployment costs."""

from statistics import mean

import dense_cue_precision as arithmetic
import dense_cue_trial as t
import dense_scale_pairs as paired
from dense_static_reason import sorts
from followups import row
from width_study import read

m, v, cut = t.m, t.v, t.cut


def metrics(records, split, ref):
    gold = [m.YES if x.yes else m.NO for x in m.panels()[split]]

    def flatten(items):
        return [x for margins, _ in items for x in margins], [
            x for _, top in items for x in top
        ]

    base, old = flatten(records[ref])
    for label, res in records.items():
        diff, top = flatten(res)
        if not len(diff) == len(top) == len(base) == len(old) == len(gold):
            raise ValueError("Incomplete probe")

        def group(values):
            return {
                i // 4 for i in range(0, len(values), 4) if min(values[i : i + 4]) > 0
            }

        a = group(diff)
        b = group(base)
        yield row(
            label,
            f"{mean(diff):.6f}",
            f"{mean(base) - mean(diff):+.6f}",
            sum(x > 0 for x in diff),
            len(a),
            len(a - b),
            len(b - a),
            sum(x == y for x, y in zip(top, gold, strict=True)),
            sum(x != y for x, y in zip(top, old, strict=True)),
        )


def precision(rep):
    if not arithmetic.DONE.exists():
        return []
    result = arithmetic.records()
    rows = []
    for fmt, data in (
        ("BF16", rep),
        ("Head", result[arithmetic.HEAD]),
        ("Full", result[arithmetic.FULL]),
    ):

        def flat(items, head=fmt == "Head"):
            return [x for block in items for x in (block if head else block[0])]

        base = flat(data["baseline"])
        for arm in arithmetic.ORDER:
            vals = flat(data[arm])
            shifts = [a - b for a, b in zip(base, vals, strict=True) if a != b]
            correct = sum(min(vals[i : i + 4]) > 0 for i in range(0, len(vals), 4))
            rows.append(
                row(
                    fmt,
                    arm,
                    f"{mean(vals):.6f}",
                    f"{mean(base) - mean(vals):+.6f}",
                    len(shifts),
                    f"{min(map(abs, shifts)):.7f}" if shifts else "—",
                    vals.count(0),
                    correct,
                )
            )
    return [
        "### How sensitive are the layer effects to arithmetic precision?",
        "",
        "This [exploratory check](ACTIVATIONS.md#does-rounding-obscure-the-effect-of-the-gate) reuses the frozen selections on the same 32 replication groups. BF16 repeats the original run. Head recomputes just the two verdict logits in FP32 from identical final states. Full recomputes the entire network in FP32 with unchanged weight values. Drop is relative to the baseline at that precision. Changed counts nonzero differences in the 128 margins. Step is the smallest observed nonzero absolute change. Ties count equal verdict scores. Four requires strict wins on all four questions.",
        "",
        "| Arithmetic | Condition | Margin | Drop | Changed | Step | Ties | Four |",
        "|---|---|" + "---:|" * 6,
        *rows,
        "",
    ]


def diagnostics(data):
    plan = data["plan"]
    idx, weak = plan["best"], plan["weak"]
    effect = [sum(scores) for scores in data["estimates"][m.MIX]]
    rep = data["replication"]
    means = {
        arm: mean(x for margins, _ in records for x in margins)
        for arm, records in rep.items()
    }
    drop = {k: means["baseline"] - v for k, v in means.items()}
    layers = drop[m.MIX] > max(drop[m.WEAK], abs(drop[m.PERMUTE]))
    channels = drop[m.KEEP] > drop[m.OTHER]
    count = sum(
        len(set(x) & set(y))
        for x, y in zip(plan["retain"][m.MIX], plan["retain"][m.CARRIED], strict=True)
    )
    header = [
        "| Condition | Margin | Drop | Binary | Four | Gained | Lost | Top correct | Changed |",
        "|---|" + "---:|" * 8,
    ]
    out = [
        "### Where did the gate combine the two clues?",
        "",
        "The [gate experiment](ACTIVATIONS.md#does-the-feed-forward-gate-combine-two-clues-or-carry-an-earlier-comparison) uses the uncut 3.25B student with its adapter disabled. Each group changes two parts of a question independently. The correct verdicts fall on opposite diagonals. We measure arithmetic after a removal, following a relation, distinguishing two measurements and recognizing when to look up a record. These are new examples of previously studied templates.",
        "",
        f"On 32 discovery groups, gradients predicted the largest loss from removing the mixed component in layer {idx} ({effect[idx]:+.6f} logits). Layer {weak} was closest to zero ({effect[weak]:+.6f}). On 32 groups with changed wording, the prediction that the selected layer would beat the weak and permutation controls {'passed' if layers else 'failed'}. The prediction that removing the selected groups across layers would cost more than removing their opposites {'passed' if channels else 'failed'}.",
        "",
        "Mixed removes the part of the product coming from separate responses to the two clues. Carried removes contributions that already respond to both clues in one input to the product. Weak removes Mixed at the control layer. Permute shuffles the Mixed displacement across channels. Selected and Other remove only the Mixed term in opposite selections of 49 groups spread over 24 layers. These interventions use the four prompts together. A zero change and removal of the hooks both reproduced the full logits exactly.",
        "",
        "Margin is the mean advantage in logits of the correct verdict over the opposite one. Drop compares it with the unmodified baseline. Binary counts positive margins out of 128. Four requires four strictly positive margins in one group. Gained and Lost count complete groups. Top correct and Changed count individual leading tokens across the entire vocabulary. A margin change alone cannot establish recovery of a complete decision.",
        "",
        *header,
        *metrics(rep, m.cases.CHECK, "baseline"),
        "",
        f"All new layouts preserve the 549 groups shared by Conditional and Local and choose 49 from the 98 groups where they disagree. Mixed and Carried select {count} of the same 49 groups. The two opposite Mixed selections have none of these 49 in common. Each keeps the same Conditional scale edits on the shared groups.",
        "",
    ]
    if cut.DONE.exists():
        rec = cut.records()
        out.extend(
            [
                "### Can the selected groups keep four answers together?",
                "",
                "The 48 new groups below use different wording again. The table uses the preceding measures on 192 prompts. Drop, Gained, Lost and Changed compare with the uncut wider student. Each compact file has 2,631,564,288 parameters and 1,258,392,480 bytes. Conditional uses Own and Local uses Moved. The new files copy existing packed blocks without requantization. We verified all selected and unrelated bytes, measured the reloaded files, and replayed the wider student.",
                "",
                *header,
                *metrics(rec["scores"], m.cases.TEST, cut.WIDER),
                "",
            ]
        )
    return out + precision(rep)


def scores(mode):
    tool = mode == v.TOOLS
    inputs = None if tool else v.h.dataset()
    for k, arm in cut.CONTROL:
        yield (
            k,
            t.prior.marker(k, arm, mode),
            t.prior.checked(t.prior.key(k, arm), mode, inputs=inputs),
        )
    for arm in t.study.ORDER:
        dest = t.study.marker(t.REF, arm, mode)
        if dest.exists():
            yield (
                arm,
                dest,
                sorts.checked(sorts.key(t.REF, arm), mode, inputs=inputs),
            )


def deployment(mode, teachers):
    if not t.study.marker(t.REF, m.MIX, mode).exists():
        return []
    tool = mode == v.TOOLS
    if tool:
        gold = teachers()[1]
        panels = {
            name: paired.keys(name, read(paired.g.h.x.h.SNAPSHOT))
            for name in paired.TESTS
        }
        skills = tuple(panels)
    else:
        gold = v.h.checked(v.h.TEACHER, v.h.dataset())
        skills = ("unaided", *v.h.UNAIDED, "evidence", "games")
    rows, costs = [], []

    def cases(results, test):
        return paired.paired(panels[test], results[test]) if tool else results[test]

    entries = list(scores(mode))
    mixed = next(s for name, _, s in entries if name == m.MIX)
    for arm, path, res in entries:
        for test in skills:
            y, x, z = (cases(entry, test) for entry in (gold, res, mixed))
            rows.append(
                row(
                    arm,
                    test,
                    *([len(res[test])] if tool else []),
                    len(x),
                    len(y),
                    len(x & y),
                    len(y - x),
                    len(x - y),
                    len((x & y) - z),
                    len((z & y) - x),
                )
            )
        doc = read(path)
        info = doc["data"] if tool else doc
        seconds = (
            sum(info[g]["seconds"] for g in ("first", "second"))
            if tool
            else sum(dt for dt, _ in info["calls"])
        )
        costs.append(
            row(arm, f"{sum(info['buffers'].values()):,.2f}", f"{seconds:.2f}")
        )
    return [
        "### How did the new group selections handle opposite searches?"
        if tool
        else "### How did the new group selections reason independently?",
        "",
        "Individual counts correct searches or readings. Complete counts opposite pairs with two successes out of 96 searches or 24 readings. Each student has 24 tokens per action and the teacher up to 768."
        if tool
        else "Complete counts pairs or games. All models have 768 tokens per turn. Unaided covers 96 pairs across six skills. There are 16 evidence pairs and 24 games.",
        "",
        "Teacher, Kept, Missed and Extra compare complete successes with the 120B teacher. The last two columns compare the teacher successes unique to each side of a comparison with Mixed. The original Conditional file must replay after the three sorts.",
        "",
        "| File | Test | "
        + ("Individual | " if tool else "")
        + "Complete | Teacher | Kept | Missed | Extra | File only | Mixed only |",
        "|---|---|" + "---:|" * (8 if tool else 7),
        *rows,
        "",
        "Runtime buffers and total generation time on this panel are measured separately from model file size.",
        "",
        "| File | MiB | Seconds |",
        "|---|---:|---:|",
        *costs,
        "",
    ]


def report(teachers):
    if not m.DONE.exists():
        return []
    return [
        *diagnostics(m.records()),
        *deployment(v.TOOLS, teachers),
        *deployment(v.THINK, teachers),
    ]
