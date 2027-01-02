"""Conditional and independent measures for the held action projection study."""

import dense_three_blind_report as blind
import dense_three_policy_common as common
import dense_three_policy_controls as free
import dense_three_policy_trial as t
from dense_channel_report import table
from followups import row

fit, n, p, q = t.fit, t.n, t.p, t.q
TITLE = "**Can one small layer learn when to act from teacher decisions?**"
ANCHOR = "can-one-small-layer-learn-when-to-act-from-teacher-decisions"


def milestones():
    for c in (*n.MODELS, free.FULL):
        for split in p.TEST:
            yield free.marker(c, split)
    for c in n.MODELS:
        for a in common.ARMS:
            yield common.study().marker(c, a)
        yield fit.marker(c)
        for a in fit.ARMS:
            yield t.marker(c, a)
    for split in p.TEST:
        for m in p.ref.MODES:
            yield p.reference(split).marker(m)


def decisions(result):
    tally = {}
    for skill in q.SKILLS:
        right, full, reached = blind.sets(result[0], skill)
        tally[skill] = (
            right,
            full,
            len(reached) // 2 if skill in q.INTERACTIVE else None,
        )
    return tally


def metrics(records):
    acc, pairs, actions, retained = [], [], [], []
    comparisons = []
    original = []
    for (model, a, s), results in records.items():
        t0 = decisions(results)
        key = [model, a, s]
        acc.append(row(*key, *(len(t0[k][0]) for k in q.SKILLS)))
        pairs.append(row(*key, *(len(t0[k][1]) for k in q.SKILLS)))
        for k in q.INTERACTIVE:
            hits, both, opens = t0[k]
            actions.append(row(*key, k, opens, len(hits), len(both)))
        if a == "teacher":
            continue
        if model in n.MODELS and (free.FULL, "free", s) in records:
            before = decisions(records[free.FULL, "free", s])
            overlap = []
            for idx in (0, 1):
                source = {(k, v) for k, r in before.items() for v in r[idx]}
                current = {(k, v) for k, r in t0.items() for v in r[idx]}
                overlap.extend(
                    (
                        len(source),
                        len(source & current),
                        len(source - current),
                        len(current - source),
                    )
                )
            original.append(row(*key, *overlap))
        if a == common.DEEP:
            for base in (common.DIRECT, common.FINAL, common.ORDERED):
                control = decisions(records[model, base, s])
                for k in q.SKILLS:
                    wins, full, _ = t0[k]
                    old, pair, _ = control[k]
                    comparisons.append(
                        row(
                            model,
                            s,
                            k,
                            base,
                            *blind.interval(wins, old),
                            len(pair - full),
                            len(full - pair),
                        )
                    )
        for m in p.ref.MODES:
            other = records.get((m, "teacher", s))
            if other is None:
                continue
            ref = decisions(other)
            for k in q.SKILLS:
                wins, full, _ = t0[k]
                old, pair, _ = ref[k]
                retained.append(
                    row(
                        *key,
                        m,
                        k,
                        len(old),
                        len(wins & old),
                        len(old - wins),
                        len(wins - old),
                        len(pair),
                        len(pair & full),
                    )
                )
    fields = "Model/Weights/Panel/" + "/".join(q.SKILLS)
    return [
        "Decisions out of 48 per skill. The learned action layers have nine possible outputs for every turn. No task labels or legal-move masks accompany the prompts. Each teacher and the free controls generate text.",
        "",
        *table(fields, acc, 3),
        "Both variants correct out of 24 pairs. Fresh changes the examples. Reworded asks the same new questions after a language or presentation change.",
        "",
        *table(fields, pairs, 3),
        "Overlap with the original 3B model on these exact cases. Its free responses have up to 24 tokens. These are descriptive counts across the seven skills. Every lost answer or pair remains a loss even if the compact system solved other problems.",
        "",
        *table(
            "Model/Weights/Panel/3B right/Kept/Lost/Gained/3B pairs/Kept/Lost/Gained",
            original,
            3,
        ),
        "Interactive tasks require an independent opening. Each successful opening leads to two possible continuations.",
        "",
        *table("Model/Weights/Panel/Skill/Openings/Right/Pairs", actions, 4),
        "Same-long compared with three controls on the identical training turns. Lost and Gained are individual decisions. Low and High are 95% bootstrap limits for the net change from 2,000 draws of whole pairs per skill. Pair losses and gains require both variants. These exploratory comparisons reuse families across phrasings.",
        "",
        *table(
            "Model/Panel/Skill/Against/Lost/Gained/Net/Low/High/Pairs lost/Pairs gained",
            comparisons,
            4,
        ),
        "Overlap with the teacher on the same decisions. Extras do not cancel missed teacher successes.",
        "",
        *table(
            "Model/Weights/Panel/Teacher/Skill/Teacher right/Kept/Missed/Extra/Teacher pairs/Pairs kept",
            retained,
            5,
        ),
    ]


def report():
    records = {}
    for c in (*n.MODELS, free.FULL):
        for split in p.TEST:
            if free.marker(c, split).is_file():
                records[c, "free", split] = free.checked(c, split)
    sites, costs, speed = [], [], []
    for split in p.TEST:
        ref = p.reference(split)
        for mode in p.ref.MODES:
            if ref.marker(mode).is_file():
                records[mode, "teacher", split] = ref.checked(mode)
    for c in n.MODELS:
        study = common.study()
        if study.marker(c, common.RESET).is_file():
            for a in common.ARMS:
                for split, res in study.checked(c, a).items():
                    if a != common.RESET:
                        if res[3][:288] != t.checked(c, fit.RESET)[split][3][:288]:
                            raise ValueError("Different matched prompts")
                        records[c, a, split] = res
                    speed.append(
                        row(
                            c,
                            a,
                            split,
                            len(res[1]),
                            len(res[2]),
                            f"{res[4]:.2f}",
                            f"{res[5]:.1f}",
                        )
                    )
        if not fit.marker(c).exists():
            continue
        d = fit.checked(c)
        sw = d["swap"]
        for i, (up, down) in enumerate(zip(sw["toward"], sw["away"], strict=True)):
            sites.append(
                row(
                    c,
                    i,
                    sw["changes"],
                    up,
                    down,
                    up - down,
                    "yes" if i == sw["site"] else "",
                )
            )
        manifest = n.z.export.checked()["files"][c]
        costs.append(
            row(
                c,
                *d["counts"],
                sw["site"],
                manifest["parameters"] + n.K * (1 + n.D),
                manifest["bytes"] + n.HEAD,
            )
        )
        present = [a for a in fit.ARMS if t.marker(c, a).exists()]
        if present != list(fit.ARMS[: len(present)]):
            raise ValueError("Missing prior action control")
        if fit.RESET not in present:
            continue
        for a in present:
            for split, res in t.checked(c, a).items():
                if a != fit.RESET:
                    records[c, a, split] = res
                speed.append(
                    row(
                        c,
                        a,
                        split,
                        len(res[1]),
                        len(res[2]),
                        f"{res[4]:.2f}",
                        f"{res[5]:.1f}",
                    )
                )
    if not costs and not records:
        return []
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Each projection reads one block and maps 2,816 coordinates to nine actions. Selected uses direct teacher targets at the layer chosen by swaps. Last uses direct targets at block 14. Shuffled permutes the direct targets. Long uses the longer teacher’s targets at the same selected site. Free uses the previous generation system with 24 tokens per turn, including the earlier combined repair at 431 MB. The evaluation excludes all examples used for the fits. Only restored action layers appear in the performance tables.",
        "",
        *table(
            "Model/Direct training turns/Long training turns/Selected block/Parameters/Bytes",
            costs,
            1,
        ),
        "Same-direct and same-long fit only the 324 turns with valid actions from both teachers. Last-long moves the second fit to block 14. Permuted shuffles longer teacher actions only among turns in the same skill and stage. These controls use the same 324 inputs.",
        "",
        *metrics(records),
        "Site selection on the training cases. Count pairs where a swap raised the teacher’s preferred margin in both directions or lowered it in both directions. The last block is excluded from selection.",
        "",
        *table("Model/Block/Changes/Toward/Away/Net/Used", sites, 1),
        "Timing includes repeated inferences and excludes loading. The full vocabulary projection is still computed. RSS is peak host process memory. Bytes include one action file, the body and its adapter. There is no stored evidence controller in this variant.",
        "",
        *table("Model/Weights/Panel/Initial/Follow-ups/Seconds/RSS MiB", speed, 3),
    ]
