"""Report guard fit, held-out intervention effects, and executed decisions separately."""

import dense_interior_report as r
import dense_live_trial as v
from followups import row

g, p = v.g, v.p


def fit_report(data):
    lines = [
        "### Did the tool adapter change the protected activations?",
        "",
        "The [matched history test](ACTIVATIONS.md#did-we-protect-the-wrong-tool-activations) uses the same 768 token sequences with the search adapter absent and present. Only the first 512 sequences enter the fit. Feature change is the length of the difference in final feed-forward inputs divided by their original length. The other columns report root mean square changes in the YES minus NO score.",
        "",
        "Native predicts the effect of the original edit with the tool adapter absent. Full predicts it with the tool adapter active. Observed measures it on the same active histories using the saved file. Error measures the difference between Full and Observed. Active protects states observed with the tool adapter. Both protects both sets. Permute pairs the original constraints with the new states after scrambling their coordinates. Those three columns give linear predictions on the active histories, before final normalization changes. The original rounded edit had to reproduce exactly.",
        "",
        "| Histories | N | Feature change | Native | Full | Observed | Error | Active | Both | Permute |",
        "|---|" + "---:|" * 9,
    ]
    for name, (a, b) in g.PANELS.items():
        stats = data["profile"][name]
        lines.append(
            row(
                name,
                b - a,
                *[
                    f"{stats[k]:.6f}"
                    for k in (
                        "feature_change",
                        "unmodified",
                        g.FULL,
                        "measured",
                        "error",
                        *g.ARMS,
                    )
                ],
            )
        )
    return [*lines, ""]


def pairings():
    previous = p.items()
    old = v.f.teacher
    cfg = old.config(previous)
    refs = [
        (old.checked(cfg, previous, k)["runs"][0][old.REPLAY], None) for k in (p.A, p.B)
    ]
    later = r.t.panels()
    cfg = r.t.config(later)
    refs.extend(
        tuple(run[r.s.REPLAY] for run in r.t.checked(cfg, later, k)["runs"])
        for k in (r.t.A, r.t.B)
    )
    return refs


def agreement(first, second, hits, n):
    all_items = set(range(n))
    if set(hits) != set(v.ORDER) or not all(
        s <= all_items for s in (first, second, *hits.values())
    ):
        raise ValueError("Incomplete teacher agreement comparison")
    panels = (first & second, all_items - (first | second), first ^ second)
    prior = hits[v.PLAIN]
    lines = [
        "### Did the gains come on questions the teacher solved twice?",
        "",
        "This additional check splits the two new wordings by the teacher’s two ordinary runs. Correct twice, incorrect twice and split refer to the teacher. Right, gained and lost refer to the student, with gains and losses relative to Compact. Each question appears in exactly one group. Reopen repeats Compact after removing the updates.",
        "",
    ]
    for label, ix in zip(
        ("Correct twice", "Incorrect twice", "Split"), panels, strict=True
    ):
        lines.extend(
            [
                f"| {label} ({len(ix)}) | Right | Gained | Lost |",
                "|---|---:|---:|---:|",
            ]
        )
        for k in v.ORDER:
            z = hits[k]
            lines.append(
                row(k, len(z & ix), len((z - prior) & ix), len((prior - z) & ix))
            )
        lines.append("")
    return lines


def decisions():
    if not v.marker(v.PLAIN).exists():
        return [], {}
    scores = {}
    for k in v.ORDER:
        if not v.marker(k).is_file():
            break
        scores[k] = [z[0] - z[1] for _, _, z in v.verified(k)["rows"]]
    lines = [
        "### Which guard kept the student’s decisions?",
        "",
        "The first two styles repeat the earlier score transfer and the next two use the new block 66 questions. Full reuses the earlier full score fit. Each style contains 128 immediate decisions. Gains and losses compare to the original compact file. Kept and missed count wins of the corresponding teacher in its first ordinary run.",
        "",
    ]
    totals = {k: [] for k in scores}
    labels = ("Earlier first", "Earlier second", "New first", "New second")
    pooled = {k: set() for k in scores}
    first, second = set(), set()
    for j, (style, items, (ref, repeat)) in enumerate(
        zip(labels, v.panels(), pairings(), strict=True)
    ):
        lines.extend(
            [
                f"| {style} | Right | Gained | Lost | Groups | Teacher wins kept | Missed |",
                "|---|" + "---:|" * 6,
            ]
        )
        ix = range(len(items))
        part = slice(j * p.N, (j + 1) * p.N)
        _, prior, _, _ = r.stats(items, scores[v.PLAIN][part], ix)
        _, winner, _, _ = r.stats(items, ref, ix)
        if j >= 2:
            offset = (j - 2) * p.N
            first.update(i + offset for i in winner)
            second.update(i + offset for i in r.stats(items, repeat, ix)[1])
        for k, z in scores.items():
            _, hit, groups, _ = r.stats(items, z[part], ix)
            if j >= 2:
                pooled[k].update(i + offset for i in hit)
            totals[k].append(len(hit))
            lines.append(
                row(
                    k,
                    len(hit),
                    len(hit - prior),
                    len(prior - hit),
                    len(groups),
                    len(winner & hit),
                    len(winner - hit),
                )
            )
        lines.append("")
    if v.RESET in pooled:
        lines.extend(agreement(first, second, pooled, 2 * p.N))
    return lines, totals


def passes(totals, tools, k):
    return (
        all(totals[k][i] >= totals[v.FULL][i] for i in (0, 1))
        and all(totals[k][i] > totals[g.PERMUTE][i] for i in (2, 3))
        and all(tools["original"][z] <= tools[k][z] for z in ("search", "reading"))
    )


def report(teacher):
    if not g.DONE.exists():
        return []
    data = g.checked()
    answers, totals = decisions()
    lines = [*fit_report(data), *answers]
    if not v.marker(g.ACTIVE, True).exists():
        return lines
    _, reference = teacher()
    table = {
        "original": v.tools.original.checked(v.tools.original.RESET),
        g.PAD: v.tools.checked(g.PAD),
        g.FULL: v.tools.checked(g.FULL),
    }
    for k in v.SEARCH:
        if not v.marker(k, True).is_file():
            break
        table[k] = v.checked(k)
    info = data["files"][g.ACTIVE]
    lines.extend(
        [
            "### Which guard kept the original searches?",
            "",
            f"Each new standalone correction uses {info['standalone_bytes']:,} bytes. The combined search adapter uses {info['tool_bytes']:,} bytes. This test allows 24 tokens per student action. Losses compare with the original adapter. Missed counts successes of the teacher with more time. The supplied reading control needs no lookup.",
            "",
            "| Guard | Searches /192 | Gained | Lost | Missed | Readings /48 | Gained | Lost | Missed |",
            "|---|" + "---:|" * 8,
        ]
    )
    for k, scores in table.items():
        counts = []
        for z in ("search", "reading"):
            u, b = scores[z], table["original"][z]
            counts.extend([len(u), len(u - b), len(b - u), len(reference[z] - u)])
        lines.append(row(k, *counts))
    lines.append("")
    if v.RESET in table:
        old_wins = table["original"]["search"]
        old_losses = old_wins - table[g.FULL]["search"]
        lines.extend(
            [
                f"The Full edit lost {len(old_losses)} original search successes. Recovered counts how many of those losses the new edit repaired. New losses count original successes the Full edit kept and the new edit lost.",
                "",
                "| Guard | Recovered | Still lost | New losses |",
                "|---|---:|---:|---:|",
            ]
        )
        for k in g.ARMS:
            solved = table[k]["search"]
            lines.append(
                row(
                    k,
                    len(old_losses & solved),
                    len(old_losses - solved),
                    len((old_wins - old_losses) - solved),
                )
            )
        lines.append("")
        result = (
            ", ".join(k for k in (g.ACTIVE, g.BOTH) if passes(totals, table, k))
            or "neither"
        )
        lines.extend(
            [
                f"The combined test required retaining all earlier tool successes, matching the Full edit on each earlier style and beating Permute on both new styles. Of the two candidates, {result} passed. Restoring the original weights reproduced the original actions.",
                "",
            ]
        )
    return lines
