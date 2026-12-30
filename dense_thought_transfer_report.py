"""Measure paired transfer and tool losses from delayed supervision separately."""

import dense_interior_report as r
import dense_thought_report as answers
import dense_thought_trial as v
from followups import row
from width_study import read

f, a = v.fit, v.fit.h.a
h, t = f.h, f.t


def wins(items, values):
    return r.stats(items, values, range(len(items)))[1]


def passes(key, pairs):
    if key not in (f.POST, f.PROTECT) or len(pairs) != 2:
        return False
    for ref, hits in pairs:
        if not (ref & hits[v.BASE]) <= hits[key]:
            return False
        if any(len(hits[key]) <= len(hits[k]) for k in (v.BASE, f.PRE, f.ANS, f.MIX)):
            return False
    return True


def together(pairs, key):
    # The two independently drawn panels reuse local row numbers.
    def union(sets):
        return {(j, i) for j, indices in enumerate(sets) for i in indices}

    before = union(hits[v.BASE] for _, hits in pairs)
    teacher = union(ref for ref, _ in pairs)
    current = union(hits[key] for _, hits in pairs)
    return (
        len(current),
        len(current - before),
        len(before - current),
        len(teacher & current),
        len(teacher - current),
        len((teacher & before) - current),
    )


def fit():
    data = f.checked()
    meta = data["output"]
    count = ", ".join(f"{n} {k}" for k, n in data["counts"].items())
    lines = [
        "### Could the student learn from the teacher’s work?",
        "",
        f"The [matched transfer](ACTIVATIONS.md#can-a-student-use-the-effect-of-deliberation-without-seeing-the-work) retained {sum(data['counts'].values())} training groups with four finished replies each ({count}). Before and After use the teacher score immediately and after deliberation. Effect uses the joint change caused by removing the eight directions from block 66. Answers uses the final replies alone. Shuffled moves the delayed effect between groups and changes signs. Protected adds output constraints to Effect after.",
        "",
        "Target RMS is the root mean square signal before rescaling to three logits. Fit error is the root mean square difference between the intended and predicted changes after rounding. Guard measures the largest absolute response of the input factor on 512 training histories. These are training measures.",
        "",
        "| File | Target RMS | Fit error | Guard | Added parameters | Added bytes | Combined tool bytes |",
        "|---|" + "---:|" * 6,
    ]
    for k in f.ARMS:
        rec = data["files"][k]
        length = data["lengths"][f.POST if k == f.PROTECT else k]
        lines.append(
            row(
                k,
                f"{length:.5f}",
                f"{rec['rmse']:.4f}",
                f"{rec['guard']:.6f}",
                f"{rec['solo']['params']:,}",
                f"{rec['solo']['bytes']:,}",
                f"{rec['tools']['bytes']:,}",
            )
        )
    lines.extend(
        [
            "",
            f"Among {meta['tokens']} additional tool tokens, the largest absolute output coefficient for one unit of the intended YES minus NO change was {meta['ordinary']:.7f} in the ordinary direction and {meta['protected']:.7f} after protection. This excludes final normalization. Actual tool calls are checked separately.",
            "",
        ]
    )
    return lines


def decisions():
    cfg = h.config()
    results = {}
    for k in v.ORDER:
        if not v.marker(k).is_file():
            break
        results[k] = v.verified(k)
    batches = v.earlier.panels()
    if any(len(doc["rows"]) != sum(map(len, batches)) for doc in results.values()):
        raise ValueError("Wrong prompt total")
    lines = [
        "### Which delayed edits kept the teacher’s successes?",
        "",
        "The reference on both recent wordings is the teacher’s free reply with up to 768 tokens. Students answer independently by choosing the higher of two scores. The difference includes unequal work allowances and answer formats. Gains and losses compare to the original compact student. Kept and missed count successes of the deliberating teacher. Lost overlap counts successes of both the original student and teacher that this version missed.",
        "",
    ]
    pairs = []
    intervals = []
    start = 0
    for idx, name in enumerate(h.c.NEW):
        items = batches[idx]
        ref = answers.correct(items, h.checked(cfg, name)["rows"])
        values = {
            k: [z[0] - z[1] for _, _, z in doc["rows"][start : start + len(items)]]
            for k, doc in results.items()
        }
        start += len(items)
        hits = {k: wins(items, vec) for k, vec in values.items()}
        pairs.append((ref, hits))
        lines.extend(
            [
                f"| {name.capitalize()} | Family | Right | Gained | Lost | Groups | Kept | Missed | Lost overlap |",
                "|---|---|" + "---:|" * 7,
            ]
        )
        for k, success in hits.items():
            for domain in ("all", *t.c.DOMAINS):
                ix = [i for i, q in enumerate(items) if domain in ("all", q.domain)]
                good = success.intersection(ix)
                baseline = hits[v.BASE].intersection(ix)
                correct = ref.intersection(ix)
                lines.append(
                    row(
                        k,
                        domain,
                        len(good),
                        len(good - baseline),
                        len(baseline - good),
                        len(answers.groups(good, ix)),
                        len(correct & good),
                        len(correct - good),
                        len((correct & baseline) - good),
                    )
                )
        lines.append("")
        if v.RESET in values:
            for k in (f.POST, f.PROTECT):
                for base in (v.BASE, f.PRE, f.ANS, f.MIX):
                    intervals.append(
                        r.interval_row(
                            name, k + " minus " + base, items, values[k], values[base]
                        )
                    )
    lines[4:4] = [
        "| Both wordings | Right /256 | Gained | Lost | Kept | Missed | Lost overlap |",
        "|---|" + "---:|" * 6,
        *(row(k, *together(pairs, k)) for k in results),
        "",
    ]
    lines.extend(
        [
            "| File | Earlier first /128 | Earlier second /128 | Irrelevant /64 | Irrelevant flips | Seconds including load for 576 |",
            "|---|" + "---:|" * 5,
        ]
    )
    for k, doc in results.items():
        offset = start
        counts = []
        for batch in batches[2:]:
            values = [
                u[0] - u[1] for _, _, u in doc["rows"][offset : offset + len(batch)]
            ]
            _, ok, _, flips = r.stats(batch, values, range(len(batch)))
            counts.append(len(ok))
            offset += len(batch)
        lines.append(row(k, *counts, flips, f"{doc['seconds']:.2f}"))
    lines.append("")
    if v.RESET in results:
        winners = [k for k in (f.POST, f.PROTECT) if passes(k, pairs)]
        outcome = (
            "The following passed the decision screen. " + ", ".join(winners)
            if winners
            else "Neither candidate passed the decision screen."
        )
        lines.extend(
            [
                f"The decision screen required beating Effect before, Answers, Shuffled and the unmodified student on both recent wordings with no loss of shared teacher wins. {outcome} All original scores replayed after removal.",
                "",
                *r.uncertainty(intervals),
            ]
        )
        if v.marker(v.RESET, True).exists():
            v.checked(v.RESET)
            old = v.tool.checked(v.tool.RESET)
            kept = [k for k in winners if retained(old, v.checked(k))]
            result = (
                ", ".join(kept) + " passed the combined test."
                if kept
                else "No file passed the combined decision and tool test."
            )
            lines.extend([result, ""])
    return lines


def retained(original, current):
    return all(original[mode] <= current[mode] for mode in ("search", "reading"))


def tools(teacher, diagnostic):
    _, reference = teacher()
    baseline = v.tool.checked(v.tool.RESET)
    lines = [
        "### Did the delayed edits keep the tool actions?",
        "",
        "All tool edits use the existing search adapter. Pad reuses the verified final-layer file with empty columns. Searches allow 24 tokens per student action. Reading provides the evidence. The teacher has more time. Gains and losses compare to the original adapter and missed counts teacher wins absent from the student. Timings exclude startup. Buffers are the reported model, adapter, compute and cache allocations.",
        "",
        "| File | Search /192 | Gained | Lost | Missed | Reading /48 | Gained | Lost | Missed | Seconds | Buffers MiB |",
        "|---|" + "---:|" * 10,
    ]
    details = []
    for k in ("original", f.prior.PAD, *v.SEARCH):
        if k == "original":
            scores = baseline
            src = v.tool.marker(v.tool.RESET)
        elif k == f.prior.PAD:
            scores = f.prior.checked(k)
            src = f.prior.marker(k)
        else:
            if not v.marker(k, True).is_file():
                break
            scores = v.checked(k)
            src = v.marker(k, True)
        doc = read(src)["data"]
        counts = []
        for name in ("search", "reading"):
            y, b = scores[name], baseline[name]
            counts.extend([len(y), len(y - b), len(b - y), len(reference[name] - y)])
        elapsed = sum(doc[q]["seconds"] for q in ("first", "second"))
        lines.append(
            row(k, *counts, f"{elapsed:.2f}", f"{sum(doc['buffers'].values()):.1f}")
        )
        lost = baseline["search"] - scores["search"]
        why = diagnostic(doc, scores["search"])
        details.append(row(k, len(lost), *h.c.fit.tools.reasons(lost, why)))
    lines.extend(
        [
            "",
            "| File | Original losses | First lookup | Later lookup | Extra request | Answer or citation | Invalid |",
            "|---|" + "---:|" * 6,
            *details,
            "",
        ]
    )
    if v.marker(v.RESET, True).exists():
        lines.extend(
            ["Restoring the original adapter reproduced the original tool actions.", ""]
        )
    return lines


def report(teacher, diagnostic):
    if not f.DONE.exists():
        return []
    lines = fit()
    if v.marker(v.BASE).exists():
        lines.extend(decisions())
    if v.marker(v.SEARCH[0], True).exists():
        lines.extend(tools(teacher, diagnostic))
    return lines
