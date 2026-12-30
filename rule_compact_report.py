"""Causal projection comparisons on the exact successes of each parent."""

from statistics import fmean

import rule_compact as c
import rule_compact_math as small
from followups import row
from rule_family_stats import grouped
from rule_math_guard_report import summary

g = small.g


def preservation(groups, old, after, alternative):
    """Mask out new wins. Exchange whole topics, including tied topics."""
    if not (old | after | alternative) <= set().union(*groups):
        raise ValueError("Different search panel")
    won, lost, better, worse, tied, p = grouped(groups, old & alternative, old & after)
    return [
        len(old),
        len(old & after),
        len(old & alternative),
        won,
        lost,
        better,
        worse,
        tied,
        f"{p:.5g}" if old else "–",
    ]


def contrasts():
    import rule_anchor_report as a
    import rule_transfer_work as work
    from rule_joint_report import families

    t = a.trial
    lines = []
    for panel in t.live.PANELS:
        convert, _, labels = a.headings(panel)
        field = labels[0]
        for source, arms in ((g.PARENT, g.ARMS), (small.PARENT, small.ARMS)):
            if not all(t.marker(k, panel).is_file() for k in (source, *arms)):
                continue
            data = {
                k: convert(t.checked(k, panel)[0])[field][1] for k in (source, *arms)
            }
            _, plain, after, shuffled, through = arms
            groups = families(panel, reading=False)
            filters = [("All", data[source])]
            if panel == "direct":
                teacher = convert(work.work.target(work.work.MODE))[field][1]
                filters.append(("Long", data[source] & teacher))
            for label, prior in filters:
                for candidate in (after, through):
                    for other in (plain, shuffled):
                        values = preservation(
                            groups, prior, data[candidate], data[other]
                        )
                        lines.append(
                            row(panel, source, label, candidate, other, *values)
                        )
    if not lines:
        return []
    return [
        "### How broadly did measured directions protect the same searches?",
        "",
        "Restrict both files to the same parent's successful searches. All includes every such search. Long requires the 120B teacher to solve it too at 768 tokens. Students use 24 tokens. Won and lost count differences in retained successes. New wins outside the parent set are excluded. The [compact replication](ACTIVATIONS.md#does-the-same-protection-survive-at-138-gb) freezes this comparison before testing the smaller file.",
        "",
        "| Panel | Parent | Filter | Projected | Control | Parent wins | Kept | Control kept | Won | Lost | Better topics | Worse | Tied | Grouped p |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "The exploratory two-sided permutation test swaps file labels within entire topics, assuming exchangeability. There are 24 topics on Direct and twelve on Year. These related comparisons have no multiplicity adjustment. Even perfect overlap on one sample cannot establish equivalence.",
        "",
    ]


def exports():
    if not c.DONE.is_file():
        return []
    refit = c.records()
    rows = []
    for k, v in refit["files"].items():
        for kind, examples in v["diagnostic"].items():
            rows.append(
                row(
                    k,
                    kind,
                    len(examples),
                    sum(r[0] for r in examples),
                    sum(r[1] for r in examples),
                    f"{fmean(r[2] for r in examples):.3f}",
                    f"{fmean(r[3] for r in examples):.3f}",
                )
            )
    result = [
        "### Could a smaller adapter recover paired decisions at 1.38 GB?",
        "",
        "Both fits start from Group Small Paired. High matches residual changes at layers 5, 10, 18 and 20 while learning the verified answers. Answers uses only the answers. Each file has 2,325,347,328 parameters and 1,382,638,976 bytes including its rank-four adapter. Each was reloaded and the original configuration restored. These diagnostics supply correct earlier tokens. The [protocol](ACTIVATIONS.md#does-the-same-protection-survive-at-138-gb) also requires independent generation.",
        "",
        "Same and Change group tool requests by whether the required action changes. First counts pairs correct at the tested decision token. Complete requires every token correct for both targets. The last two columns average the cosine similarity of the paired change with the wider student's change at two sets of four layers.",
        "",
        "| File | Test | Pairs | First | Complete | High sites | Low sites |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if small.DONE.is_file():
        trial = small.records()
        held = []
        for k, v in [
            (small.PARENT, {"held": trial["start"], "tools": trial["tools"]}),
            *trial["files"].items(),
        ]:
            inside = (
                f"{100 * fmean(z[1] for z in v['geometry']):.3f}%"
                if "geometry" in v
                else "–"
            )
            counts = [summary(v["held"][b])[-1] for b in g.FORMATS]
            held.append(row(k, inside, *counts, *v["tools"]["reserved"][1:5]))
        result.extend(
            [
                "Tool directions are estimated anew on 24 prompts. Inside measures the mean fraction of the change in that span by layer. Product counts require both three-digit answers with earlier digits supplied. Tool counts compare correct next tokens on 72 other prompts.",
                "",
                "| File | Inside | Direct /32 | Expression /32 | Prior tokens | Correct | Gained | Lost |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
                *held,
                "",
            ]
        )
    return result


def deployment():
    """All three independently generated outcomes on each available compact file."""
    import rule_anchor_report as a
    import rule_product_alone as products
    import rule_transfer_work as work

    t = a.trial

    def ready(k):
        return t.marker(k, "direct").is_file() and products.marker(k).is_file()

    if not all(ready(k) for k in c.ARMS):
        return []
    convert, _, labels = a.headings("direct")
    target = convert(work.work.target(work.work.MODE))
    full = products.checked(products.s.TEACHER)[0]["deliberating"]["both wordings"]
    teacher = [full, *(target[k][1] for k in labels)]
    titles = ["Products", *labels]
    rows = []
    summaries = []
    panels = {}
    names = (c.PARENT, g.PARENT, small.PARENT, c.ARMS[1], *small.ARMS)
    for k in names:
        if ready(k):
            values, (seconds, buffers) = t.checked(k, "direct")
            scores = convert(values)
            calculation = products.checked(k)[0]["direct"]["both wordings"]
            items = [calculation, *(scores[name][1] for name in labels)]
            panels[k] = items
            summaries.append(
                row(
                    k,
                    *(len(x) for x in items),
                    f"{sum(buffers.values()):,.2f}",
                    f"{seconds:.2f}",
                )
            )
    for k, items in panels.items():
        if k == small.PARENT:
            continue
        for title, prior, current, goal in zip(
            titles, panels[small.PARENT], items, teacher, strict=True
        ):
            rows.append(
                row(
                    k,
                    title,
                    len(current),
                    len(current - prior),
                    len(prior - current),
                    len((prior - current) & goal),
                    len(current & goal),
                    len(goal - current),
                )
            )
    return [
        "### Which abilities survived in the exported 1.38 GB files?",
        "",
        "Every student gets 24 tokens per action. Group Small Paired is the starting 1.38 GB layout. Paired High is the 1.62 GB reference. Compact High uses its training procedure at the smaller width. Compact Answers learns from verified answers only. Products require both questions right under two wordings. Memory and seconds cover the two evidence catalogs, including readings. They measure server buffers and generation time for the full action histories. More calls or longer answers can increase time.",
        "",
        "| File | Product pairs /32 | Search /192 | Read /48 | Buffer MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|",
        *summaries,
        "",
        "Use Compact High as the starting point for every row below. Gained and lost count the exact same questions. Teacher losses count the subset of lost successes that the 120B teacher solved at 768 tokens. Kept and missed compare with all of that teacher's successes. All tests here use independent generation.",
        "",
        "| File | Test | Solved | Gained | Lost | Teacher losses | Kept | Missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
