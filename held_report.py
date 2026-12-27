"""Compare paired decisions on unseen evidence and unseen maps."""

from statistics import mean

import block_cut as removal
import card_focus
import channel_deploy
import command_row
import held_rules as r
import held_sources as h
import next_lookup
import norm_transfer
import order_effect
import second_width
from choice_report import NEEDS, summary
from condition_report import interval
from followups import row
from trained_report import overlap
from width_study import read

Q4 = h.e.TRAINED
LABELS = {
    **h.MODELS,
    **removal.ALL,
    **command_row.LABELS,
    **order_effect.FILES,
    **norm_transfer.FILES,
    **card_focus.ALL,
    **second_width.FILES,
    **channel_deploy.FILES,
    **next_lookup.FILES,
}


def delta(source, candidate, n, group=1):
    if (candidate | source) - set(range(n * group)):
        raise ValueError("Out-of-panel success")
    changes = [
        100
        * sum(int(k in candidate) - int(k in source) for k in range(i, i + group))
        / group
        for i in range(0, n * group, group)
    ]
    return [*overlap(source, candidate), f"{mean(changes):+.2f}", interval(changes)]


def costs(k, limit, phase, mark):
    data = read(mark)["resources"]
    if not data:
        return []
    return [
        row(
            limit,
            phase,
            LABELS[k],
            f"{h.e.rev.student_file(k).stat().st_size:,}",
            f"{data['buffers']['model']:,.1f}",
            f"{sum(data['buffers'].values()):,.1f}",
            f"{data['seconds']:.2f}",
        )
    ]


def report():
    tools, changes, rules, selection, resources = [], [], [], [], []
    catalog, usage, retention = [], [], []
    for mode, limit in h.e.pr.MODES.items():
        seen = {
            k: summary(h.checked(k, mode), h.questions())
            for k in LABELS
            if h.marker(k, mode).exists()
        }
        maps = {k: r.checked(k, mode) for k in LABELS if r.marker(k, mode).exists()}
        if mode == "direct":
            retention = retained(seen, maps)
        for k, d in seen.items():
            web = d["web"]
            joint = web[-1] & d["read"][-1]
            tools.append(
                row(
                    limit,
                    LABELS[k],
                    len(web[0]),
                    len(web[3]),
                    len(web[-1]),
                    len(d["read"][-1]),
                    len(joint),
                    len(d["catalog"][-1]),
                    len(d["both"][-1]),
                    sum(len(v[4]) for v in d.values()),
                )
            )
            raw = read(h.marker(k, mode))["rows"]
            usage.append(
                row(
                    limit,
                    LABELS[k],
                    sum(len(x["actions"]) for x in raw),
                    f"{sum(y[2] for x in raw for y in x['actions']):,}",
                    sum(len(v[2]) for v in d.values()),
                    sum(len(v[3]) for v in d.values()),
                    len(set.intersection(*(v[-1] for v in d.values()))),
                )
            )
            for need in ("both", "catalog"):
                a = d[need]
                first = [
                    rec["actions"][0][0]
                    for rec in raw
                    if rec["uid"].startswith(need + "-")
                ]
                catalog.append(
                    row(
                        limit,
                        LABELS[k],
                        NEEDS[need],
                        len(a[0]),
                        first.count("web"),
                        first.count("invalid"),
                        first.count("cutoff"),
                        len(a[1]),
                        len(a[2]),
                        len(a[3]),
                    )
                )
            resources.extend(costs(k, limit, "Sources", h.marker(k, mode)))
            if k != "teacher":
                for role, desc in NEEDS.items():
                    for ref in ("teacher", Q4):
                        if ref != k and ref in seen:
                            changes.append(
                                row(
                                    limit,
                                    h.MODELS[ref],
                                    LABELS[k],
                                    desc,
                                    *overlap(seen[ref][role][-1], d[role][-1]),
                                )
                            )
        for k, (exact, solved, complete, cut) in maps.items():
            lost = (
                len(maps["teacher"][1] - solved)
                if "teacher" in maps and k != "teacher"
                else "–"
            )
            before = (
                overlap(maps[Q4][1], solved)
                if Q4 in maps and k != "teacher"
                else ["–"] * 3
            )
            rules.append(
                row(
                    limit,
                    LABELS[k],
                    exact,
                    len(solved),
                    len(complete),
                    cut,
                    *before,
                    lost,
                )
            )
            resources.extend(costs(k, limit, "Maps", r.marker(k, mode)))
        for ref, title in h.MODELS.items():
            if ref == h.LEAD:
                continue
            if h.LEAD in seen and ref in seen:
                for key in ("web", "read"):
                    selection.append(
                        row(
                            limit,
                            NEEDS[key],
                            title,
                            *delta(seen[ref][key][-1], seen[h.LEAD][key][-1], 12),
                        )
                    )
            if h.LEAD in maps and ref in maps:
                selection.append(
                    row(
                        limit,
                        "Maps",
                        title,
                        *delta(maps[ref][1], maps[h.LEAD][1], r.N, 3),
                    )
                )
    if not tools:
        return []
    out = [
        "## Does the selected ordering transfer to unfamiliar records and rules?",
        "",
        "The [comparison plan](ACTIVATIONS.md#can-the-nineteen-layer-result-predict-behavior-on-new-records-and-maps) fixes the selected nineteen layers and two random groups of nineteen in advance. The Q3 files use the same number of bits in each layer. Mixed sort seven changes both the grouping and the precision. Each budget is in tokens per reply. Direct answers have 24 tokens. Deliberation has 768. Rows appear as the files finish. The later removal experiments use the same evaluation cases and are exploratory.",
        "",
        "### Can the model request a new record and use it?",
        "",
        "Twelve new exhibits have new identifiers, cards and months from another year. Each test uses the same frozen USGS results and a separate local card index. Each exhibit has two comparison directions. Request counts correct first web calls when the card is present. Answer also requires the right result, identifier and value with no redundant call.",
        "",
        "The next five columns count complete pairs out of twelve. Web, Catalog and Both identify the missing sources. Read supplies everything. Joint requires both Web and Read for the same exhibit. Cut counts replies that hit the limit across 96 questions. No question sends benchmark content to an external source.",
        "",
        "| Limit | File | Request /24 | Answer /24 | Web | Read | Joint | Catalog | Both | Cut |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *tools,
        "",
        "### Which step fails when the card is missing?",
        "",
        "Each row has 24 questions. The first four counts describe the initial reply. Card requires the correct name. Web means an observation was requested first. Invalid includes unrecognized commands or keys. Cut means the first reply reached the token limit. Sufficient counts all necessary evidence obtained. Correct includes grounded answers with redundant calls. Minimal also requires avoiding unnecessary calls.",
        "",
        "| Limit | File | Missing | Card | Web | Invalid | Cut | Sufficient | Correct | Minimal |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *catalog,
        "",
        "### How much did the longer answer budget buy?",
        "",
        "Turns count all model replies. Output tokens include intermediate work, commands and final answers as counted by each engine. Tokenizers differ across models. Correct allows extra lookups. Minimal requires exactly the necessary calls. All eight counts exhibits where both comparison directions succeeded with only necessary calls in all four conditions.",
        "",
        "| Limit | File | Turns | Output tokens | Correct /96 | Minimal /96 | All eight /12 |",
        "|---:|---|---:|---:|---:|---:|---:|",
        *usage,
        "",
        *retention,
    ]
    if rules:
        out += [
            "### Which rule successes survive on sixteen new maps?",
            "",
            "Each of 48 starting positions needs six correct answers across two stopping points and three versions of the map. A complete map requires all eighteen answers. No external evidence is available. Kept, Lost and New compare starts with trained Q4. Missed counts starts solved by the 120B teacher and lost by this file under the same deadline.",
            "",
            "| Limit | File | Answers /288 | Starts /48 | Maps /16 | Cut | Kept | Lost | New | Missed |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rules,
            "",
        ]
    if selection:
        out += [
            "### Do the selected nineteen layers beat random placements?",
            "",
            "Read each row from the named reference to the selected nineteen. The differences are percentage points of complete web or reading pairs, or six-answer starts. Exploratory 95% intervals resample the twelve exhibits or the sixteen maps 2,000 times. A zero observed difference still leaves uncertainty about new cases.",
            "",
            "| Limit | Panel | Reference | Kept | Lost | New | Change | 95% interval |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
            *selection,
            "",
        ]
    if changes:
        out += [
            "### Which source decisions did the students lose?",
            "",
            "Each row compares the same twelve pairs under the same starting evidence. A correct guess without obtaining required evidence fails. New counts answers the reference missed.",
            "",
            "| Limit | Reference | File | Missing | Kept | Lost | New |",
            "|---:|---|---|---|---:|---:|---:|",
            *changes,
            "",
        ]
    if resources:
        out += [
            "### How much memory and generation time did each file use?",
            "",
            "Reported GPU buffers include weights, cache and compute. Seconds sum timed generation calls on the GB10. Different numbers of tool turns and output tokens affect timing. The separate data services and model startup are excluded.",
            "",
            "| Limit | Panel | File | Bytes | Model MiB | Total MiB | Seconds |",
            "|---:|---|---|---:|---:|---:|---:|",
            *resources,
            "",
        ]
    return out


def retained(seen, maps):
    def valid(d):
        return set.union(*(q[3] for q in d.values()))

    parents = {
        **{
            k: source
            for family in command_row.STUDIES.values()
            for source, files in family.items()
            for k in files
        },
        **dict.fromkeys(norm_transfer.FILES, norm_transfer.SOURCE),
        **norm_transfer.PARENTS,
        **dict.fromkeys(card_focus.ALL, card_focus.SOURCE),
        **dict.fromkeys(second_width.RAW, second_width.SOURCE),
        **second_width.REPAIR,
        **dict.fromkeys(channel_deploy.FILES, second_width.SOURCE),
        **dict.fromkeys(next_lookup.FILES, next_lookup.SOURCE),
    }
    records = []
    for k, parent in parents.items():
        if not {k, parent, "teacher"} <= seen.keys() & maps.keys():
            continue
        a, z = valid(seen[parent]), valid(seen[k])
        ref, current = maps[parent][1], maps[k][1]
        records.append(
            row(
                LABELS[parent],
                LABELS[k],
                len(z),
                *overlap(a, z),
                len(valid(seen["teacher"]) - z),
                len(current),
                *overlap(ref, current),
                len(maps["teacher"][1] - current),
            )
        )
    if not records:
        return []
    return [
        "### Which previous successes did each edit preserve?",
        "",
        "Each side compares exactly the same questions at 24 tokens per reply. Evidence counts individual answers that used exactly the required sources, out of 96. Starts count complete six-answer sets out of 48. Kept, Lost and New compare to the immediate parent. Missed counts direct teacher successes lost by the candidate. The direct teacher solved only two complete rule starts. The longer teacher solved all 48.",
        "",
        "| Parent | File | Evidence | Kept | Lost | New | Missed | Starts | Kept | Lost | New | Missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *records,
        "",
    ]
