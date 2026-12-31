"""Show the weight audit separately from independent deployment outcomes."""

import dense_copy_trial as trial
import dense_deliberation_report as ref
from followups import row

c, t, prior = trial.copies, trial.t, trial.prior


def scores(panel, results):
    if panel == t.BOUND:
        s = results["boundary"]
        return {"comparisons": (s["solved"], s["groups"])}
    out = {
        key: (results[key], ref.card.pairs(results[key]))
        for key in ("search", "reading")
    }
    for key in ref.q.SETS:
        out[key] = (results[key][0], results[key][-1])
    return out


def teachers(panel):
    from dense_report import teacher

    if panel == t.BOUND:
        return {
            cap: scores(panel, {"boundary": v})
            for cap, v in t.b.checked(t.b.TEACHER)[2].items()
        }
    out = {}
    for cap, data in zip(ref.q.LIMITS, teacher(), strict=True):
        others = {k: ref.q.checked(k, cap)[1] for k in ref.q.SETS}
        out[cap] = scores(panel, {**data, **others})
    return out


def runs(panel):
    active = {
        k: [a for a in (*c.WRITES, c.RESET) if trial.marker(k, a, panel).is_file()]
        for k in c.LAYOUTS
    }
    if not any(active.values()):
        return []
    wide = scores(panel, prior.checked(c.pack.WIDE, panel)[2])
    refs = teachers(panel)
    rows, costs, losses, replies = [], [], [], []
    for k, arms in active.items():
        if not arms:
            continue
        _, ordinary, measures = prior.checked(k, panel)
        original = scores(panel, measures)
        for arm in arms:
            cfg, data, result = trial.checked(k, arm, panel)
            if panel == t.BOUND:
                before = ordinary["trials"][t.FIRST]["rows"]
                after = data["trials"][t.FIRST]["rows"]
                changed = sum(a != b for a, b in zip(before, after, strict=True))
                starts = [text.split()[:1] for text, _, _ in after]
                replies.append(
                    row(
                        k,
                        arm,
                        changed,
                        sum(x in (["YES"], ["NO"]) for x in starts),
                        starts.count(["WEB"]),
                        starts.count(["FACT"]),
                    )
                )
            for key, (hits, groups) in scores(panel, result).items():
                base, _ = original[key]
                parent, _ = wide[key]
                rows.append(
                    row(
                        k,
                        arm,
                        key,
                        len(parent),
                        len(base),
                        len(hits),
                        len(groups),
                        len(hits - base),
                        len(base - hits),
                        len(parent - hits),
                    )
                )
                for cap, answers in refs.items():
                    solved, complete = answers[key]
                    losses.append(
                        row(
                            k,
                            arm,
                            key,
                            cap,
                            len(solved),
                            len(solved - hits),
                            len(complete),
                            len(complete - groups),
                        )
                    )
            costs.extend(ref.expense(k, arm, cfg, data, panel))
    return [
        "Fold keeps each contribution with its own input. Shift rotates the same contributions among those inputs. Reset must reproduce the ordinary compact responses. Each run also requires a reversed replay. Gains and losses compare correct answers with the original compact file. Missing compares with wide Dual.",
        "",
        "| File | Edit | Task | Wide | Original | Correct | Groups | Gained | Lost | Missing |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Teacher losses count previously solved questions and complete groups at each token budget.",
        "",
        "| File | Edit | Task | Teacher cap | Teacher correct | Lost | Teacher groups | Groups lost |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *losses,
        "",
        *(
            [
                "Changed counts different replies against the ordinary compact model. Starts count the first word, even when later fields were wrong.",
                "",
                "| File | Edit | Changed /240 | YES or NO | WEB | FACT |",
                "|---|---|---:|---:|---:|---:|",
                *replies,
                "",
            ]
            if replies
            else []
        ),
        *ref.cost_table(costs),
    ]


def report():
    if not c.DONE.is_file():
        return []
    records = c.checked()["exports"]
    rows = []
    for k in c.LAYOUTS:
        target = records[k][c.FOLD]
        count = sum(target["counts"])
        rows.append(
            row(
                k,
                target["parameters"],
                target["bytes"],
                count,
                len(c.p.ADAPTED) * c.EXTRA - count,
                f"{target['error']:.8f}",
            )
        )
    return [
        "**What survives when duplicate channels are removed?** [Check both input projections](ACTIVATIONS.md#can-we-preserve-the-trained-contribution-of-duplicate-channels-during-export) in all 26 layers. Each of the 96 extra channels has an exact match and a zero base output. All 1,536 copies across 16 adapted layers have nonzero learned contributions. The edit adds an adapter column to the matching survivor when available. Unmatched counts copies whose originals were also cut. Error is the largest absolute change from rounding a sum to half precision. Neither file size nor parameter count changes.",
        "",
        "| File | Parameters | Bytes | Matched | Unmatched | Rounding error |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *runs(t.BOUND),
        *runs(t.TRANSFER),
    ]
