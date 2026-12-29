"""Public summaries for local reconstruction without prompts or hidden states."""

from statistics import mean

import rule_local_repair as repair
from followups import row

m = repair.m


def partitions():
    return {
        "Database first": m.turns.KINDS[:5:2],
        "Web first": m.turns.KINDS[1:4:2],
        "Read": ("reading",),
        "Follow-up": m.turns.KINDS[6:],
        "Multiply": ("product",),
        **{k: (k,) for k in m.b.SKILLS[2:]},
    }


def comparison(results):
    def solved(name, skills):
        return {(k, i) for k in skills for i in m.b.choice.hits(results[name][k])}

    rows = []
    for label, skills in partitions().items():
        prior = solved(repair.PARENT, skills)
        wide = solved("during", skills)
        n = sum(len(results["during"][k]) for k in skills)
        for name in repair.ARMS:
            now = solved(name, skills)
            rows.append(
                row(
                    label,
                    name,
                    n,
                    len(wide),
                    len(prior),
                    len(now),
                    len(now - prior),
                    len(prior - now),
                    len(wide - now),
                )
            )
    return rows


def report():
    if not repair.DONE.is_file():
        return []
    data = repair.checked()
    ref = repair.SOURCE.records()["files"][repair.PARENT]
    groups = m.site_groups(ref["widths"])
    discovery, check = (m.ranking(groups, data["maps"][stage]) for stage in m.STAGES)
    layout = repair.layout(groups, discovery, repair.ARMS[0])
    sites = []
    for width, group in zip(m.WIDTHS, groups, strict=True):
        for i in sorted(group, key=lambda i: (-discovery[i], i)):
            changes = m.contrast(data["maps"]["check"][str(i)])
            sites.append(
                row(
                    i,
                    width,
                    layout[i],
                    f"{discovery[i]:.4f}",
                    f"{check[i]:.4f}",
                    sum(v > 0 for v in changes),
                )
            )
    high, low = (
        mean(check[i] for i, r in layout.items() if r == target) for target in (64, 16)
    )
    return [
        "### Can the reduced layers predict their missing output?",
        "",
        f"The [intervention](ACTIVATIONS.md#can-surviving-channels-reconstruct-the-missing-database-decision) compares giving each prompt its own missing response with exchanging responses across matched displays. A positive value favors the correct tool relative to the other tool. The score averages both directions in each of 24 pairs. Check uses six different database keys. In Check, the preferred nine layers averaged {high:+.4f} logits and the other nine averaged {low:+.4f}. The pairs share topics and cannot be counted as independent replications.",
        "",
        "| Layer | Groups kept | High rank | Selection | Check | Positive on check /24 |",
        "|---:|---:|---:|---:|---:|---:|",
        *sites,
        "",
        "High allocates rank 64 to the preferred layers within each width and 16 to the rest. Low reverses those choices. Even uses 40 throughout the 18 narrowed layers. All three use the same packed base and leave eight full-width layers unchanged. Each cost below is for one deployment.",
        "",
        "| File | Parameters | Bytes | Adapter bytes |",
        "|---|---:|---:|---:|",
        *(
            row(name, f"{v['parameters']:,}", f"{v['bytes']:,}", f"{v['adapter']:,}")
            for name, v in [(repair.PARENT, ref), *data["files"].items()]
        ),
        "",
        "A correct response requires every prediction through stop to match, given the preceding correct tokens. The last four skills also supply the prior work. Gains and losses compare to the corrected isolated parent on the same responses. Missing counts During successes lost by the repair. These controls do not measure autonomous searches or unaided reasoning.",
        "",
        "| Task | File | Cases | During | Parent | Solved | Gained | Lost | Missing |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *comparison(data["scores"]),
        "",
    ]
