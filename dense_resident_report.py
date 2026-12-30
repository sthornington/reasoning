"""Do the same model and adapter work on both tasks?"""

import dense_resident_parts as parts
import dense_resident_trial as t
import dense_thought_report as r
import dense_thought_transfer_report as original
from followups import row
from width_study import read

f, h = t.f, t.c.f.h


def passes(k, paired, tools):
    if (
        k not in (f.EFFECT, f.BOUND)
        or len(paired) != 2
        or not original.retained(tools[f.PAD], tools[k])
    ):
        return False
    controls = (f.PAD, f.ZERO, f.MIX, f.ANSWER if k == f.EFFECT else f.LABEL)
    return all(
        (refs & hits[f.PAD]) <= hits[k]
        and all(len(hits[k]) > len(hits[c]) for c in controls)
        for refs, hits in paired
    )


def fit():
    doc = f.checked()
    lines = [
        "### Did activating the search adapter change the fit?",
        "",
        f"The [same deployable file](ACTIVATIONS.md#can-one-set-of-weights-handle-both-decisions-and-searches) now handles immediate decisions and tools. On 128 fit prompts, activating the padded search adapter changed {doc['changed']} immediate choices. The root mean square change in the YES minus NO score was {doc['drift']:.3f} logits.",
        "",
        "Zero targets a tie without using the teacher’s answers. Effect uses the intervention after deliberation. Answer uses the teacher’s final choice. Hinge penalizes only predictions that fall short of the signed target. Shuffle reassigns causal effects across training groups. Fit counts predicted agreement with the teacher on training inputs. The last three columns show the predicted root mean square change in the YES minus NO score for training histories and two separate probes. These estimates use the original normalization scale.",
        "",
        "| File | Adapter parameters | Adapter bytes | Fit /128 | Input norm | Protected /512 | Reasoning /192 | Commands /64 |",
        "|---|" + "---:|" * 7,
    ]
    for k in f.ARMS:
        rec = doc["edits"][k]
        lines.append(
            row(
                k,
                f"{rec['params']:,}",
                f"{rec['bytes']:,}",
                rec["training"],
                *(f"{rec[v]:.5f}" for v in ("norm", "fit", "reasoning", "commands")),
            )
        )
    return [*lines, ""]


def decisions(results):
    batches = t.v.earlier.panels()
    cfg = h.config()
    pairs = []
    details = []
    for j, name in enumerate(h.c.NEW):
        items = batches[j]
        ref = r.correct(items, h.checked(cfg, name)["rows"])
        ix = slice(j * t.p.N, (j + 1) * t.p.N)
        hits = {k: original.wins(items, val[ix]) for k, val in results.items()}
        pairs.append((ref, hits))
        for k, win in hits.items():
            details.append(
                row(
                    k,
                    name,
                    len(win),
                    len(win - hits[f.PAD]),
                    len(hits[f.PAD] - win),
                    *(
                        sum(i in win and q.domain == d for i, q in enumerate(items))
                        for d in h.t.c.DOMAINS
                    ),
                    len(r.groups(win, range(len(items)))),
                    len(ref - win),
                )
            )
    lines = [
        "### Which decisions survived with the search weights active?",
        "",
        "Pad keeps the original search adapter with empty space for the edit. Original-fit uses the previous delayed effect edit trained with search off. Each combined adapter is active for every input. Gains and losses compare against Pad. Missed counts strict teacher successes absent from immediate student choices. The teacher generated a full reply.",
        "",
        "| File | First /128 | Second /128 | Total /256 | Gained | Lost | Missed | Older first /128 | Older second /128 | Irrelevant /64 | Seconds |",
        "|---|" + "---:|" * 10,
    ]
    return lines, pairs, details, batches


def report(teacher, diagnostic):
    if not f.DONE.exists():
        return []
    lines = fit()
    if not t.marker(f.PAD).exists():
        return lines
    docs = {}
    for k in f.ORDER:
        if not t.marker(k).exists():
            break
        docs[k] = t.verified(k)
    values = {k: [s[0] - s[1] for _, _, s in doc["rows"]] for k, doc in docs.items()}
    headings, pairs, details, batches = decisions(values)
    lines.extend(headings)
    for k, vec in values.items():
        first, second = (len(hits[k]) for _, hits in pairs)
        gains = sum(len(h[k] - h[f.PAD]) for _, h in pairs)
        losses = sum(len(h[f.PAD] - h[k]) for _, h in pairs)
        missed = sum(len(ref - h[k]) for ref, h in pairs)
        start = 2 * t.p.N
        older = []
        for batch in batches[2:]:
            older.append(len(original.wins(batch, vec[start : start + len(batch)])))
            start += len(batch)
        lines.append(
            row(
                k,
                first,
                second,
                first + second,
                gains,
                losses,
                missed,
                *older,
                f"{docs[k]['seconds']:.2f}",
            )
        )
    lines.extend(
        [
            "",
            "Times include loading and all 576 immediate decisions. A group requires four correct answers. Lookup asks whether another source is needed.",
            "",
            "| File | Wording | Total | Gained | Lost | Arithmetic | Logic | Evidence | Lookup | Groups | Missed |",
            "|---|---|" + "---:|" * 9,
            *details,
            "",
        ]
    )
    if f.RESET in docs:
        lines.extend(
            ["Reopening the padded adapter reproduced all original scores.", ""]
        )
        lines.extend(parts.report(batches, values, f))
    if not t.marker(f.PAD, True).exists():
        return lines
    _, reference = teacher()
    tools = {}
    lines.extend(
        [
            "### Did the same file preserve the tool actions?",
            "",
            "Both catalogs allow 24 tokens per action. The teacher has a longer allowance. The runner checks that each model and adapter matches the immediate trial. Reported buffers include model, compute, cache and adapter. Timings exclude startup.",
            "",
            "| File | Searches /192 | Gained | Lost | Missed | Reading /48 | Gained | Lost | Missed | Seconds | Buffers MiB |",
            "|---|" + "---:|" * 10,
        ]
    )
    for k in f.ORDER:
        if not t.marker(k, True).exists():
            break
        tools[k] = t.checked(k)
        doc = read(t.marker(k, True))["data"]
        cols = []
        for q in ("search", "reading"):
            a, b = tools[k][q], tools[f.PAD][q]
            cols.extend((len(a), len(a - b), len(b - a), len(reference[q] - a)))
        elapsed = sum(doc[z]["seconds"] for z in ("first", "second"))
        lines.append(
            row(k, *cols, f"{elapsed:.2f}", f"{sum(doc['buffers'].values()):.1f}")
        )
    lines.append("")
    if f.OLD in tools:
        base = tools[f.PAD]["search"]
        earlier = tools[f.OLD]["search"]
        lines.extend(
            [
                "The previous fit lost "
                + str(len(base - earlier))
                + " original search successes. Recovered counts those now correct. Newly lost counts failures on searches solved by both Pad and Original-fit. The last five columns locate all losses relative to Pad. Reached answer counts the searches with all expected calls followed by a final answer, including incorrect decisions and citations.",
                "",
                "| File | Retained | Recovered | Newly lost | Reached answer /192 | First lookup | Later lookup | Extra call | Answer or citation | Invalid |",
                "|---|" + "---:|" * 9,
            ]
        )
        for k, scores in tools.items():
            current = scores["search"]
            stages = diagnostic(read(t.marker(k, True))["data"], current)
            failures = h.c.fit.tools.reasons(base - current, stages)
            if sum(failures) != len(base - current):
                raise ValueError("Missing source of search loss")
            lines.append(
                row(
                    k,
                    len(base & current),
                    len((base - earlier) & current),
                    len((base & earlier) - current),
                    sum(z in ("right", "answer") for z in stages.values()),
                    *failures,
                )
            )
        lines.append("")
    if f.RESET in tools:
        winners = [k for k in (f.EFFECT, f.BOUND) if passes(k, pairs, tools)]
        result = (
            ", ".join(winners) + " passed the combined screen."
            if winners
            else "Neither causal edit passed the combined screen."
        )
        lines.extend(
            ["All original tool actions replayed after removal. " + result, ""]
        )
    return lines
