"""Decision-level transfer and misses against each matched teacher budget."""

from collections import Counter

import rule_station as s
from followups import row

BASES = {
    "during": (),
    "shield": ("during",),
    s.t.keep.PARENT: ("shield",),
    s.CONTROL: ("shield", s.t.keep.PARENT),
    s.t.keep.ARMS[0]: ("shield", s.t.keep.PARENT, s.t.keep.ARMS[1]),
    s.t.keep.ARMS[1]: ("shield", s.t.keep.PARENT),
}


def comparison(groups, before, after):
    if (
        len(groups) != 6
        or len(set().union(*groups)) != sum(map(len, groups))
        or not (before | after) <= set().union(*groups)
    ):
        raise ValueError("Unmatched station groups")
    delta = [len(g & after) - len(g & before) for g in groups]
    return (
        len(after - before),
        len(before - after),
        sum(x > 0 for x in delta),
        sum(x < 0 for x in delta),
        delta.count(0),
    )


def report():
    if not s.d.READY.exists():
        return []
    book = s.d.load()
    if s.read(s.d.READY) != {"seal": s.d.seal(book)}:
        raise ValueError("Different challenge")
    header = [
        "### Did the edit transfer to weather station records?",
        "",
        "This [independent draw](ACTIVATIONS.md#will-the-card-repair-transfer-to-a-new-decision) uses fictional stations and a sealed rainfall archive on the local machine. Each model can request registry records and measurements over the same two read-only MCP tools. This checks a change of subject within a familiar tool protocol. It does not measure live internet research. No station data went into the weights.",
        "",
        "Twelve stations each have two threshold directions and six displays. One display supplies both records. The other five require a lookup. No sources means neither required record was supplied. Enough after registry means an applicable measurement was already visible. Successful searches require the exact calls and arguments, decision, serial number and rainfall total. Opening scores only the first call. Pairs require both directions to pass. Blank tables await completed runs.",
        "",
    ]
    summary, changes, cost, openings = [], [], [], []
    cases = s.d.panel(book)
    for mode in s.MODES:
        budget = s.e.pr.MODES[mode]
        if not s.marker(s.TEACHER, mode).exists():
            continue
        values = {}
        for arm in s.roles(mode):
            if not s.marker(arm, mode).exists():
                continue
            groups, data = s.checked(arm, mode)
            values[arm] = groups
            for kind, (n, hits) in groups.items():
                teacher = values[s.TEACHER][kind][1]
                summary.append(
                    row(
                        budget,
                        arm,
                        kind,
                        n,
                        len(hits),
                        len(teacher),
                        len(hits & teacher),
                        len(teacher - hits),
                        len(hits - teacher),
                    )
                )
            first = Counter(
                r["actions"][0][0]
                for q, r in zip(cases, data["rows"], strict=True)
                if q["need"] != "read"
            )
            kinds = ("facts", "web", "answer", "invalid", "cutoff")
            if sum(first.values()) != 120 or set(first) - set(kinds):
                raise ValueError("Unrecognized first action")
            openings.append(row(budget, arm, *(first[k] for k in kinds)))
            actions = [a for item in data["rows"] for a in item["actions"]]
            cost.append(
                row(
                    budget,
                    arm,
                    len(actions),
                    sum(a[2] for a in actions),
                    sum(a[0] == "cutoff" for a in actions),
                    f"{data['seconds']:.2f}",
                    f"{sum(data['buffers'].values()):,.2f}"
                    if "buffers" in data
                    else "—",
                )
            )
        for arm, references in BASES.items():
            if arm not in values:
                continue
            for ref in references:
                if ref not in values:
                    continue
                for kind, (_, current) in values[arm].items():
                    prior = values[ref][kind][1]
                    union = current | prior
                    buckets = [
                        {
                            i
                            for i in union
                            if (i if isinstance(i, str) else i[0])
                            in book.TOPICS[j : j + 2]
                        }
                        for j in range(0, 12, 2)
                    ]
                    teacher = values[s.TEACHER][kind][1]
                    changes.append(
                        row(
                            budget,
                            arm,
                            ref,
                            kind,
                            *comparison(buckets, prior, current),
                            len((current - prior) & teacher),
                            len((prior - current) & teacher),
                        )
                    )
    if not summary:
        return header + [
            "The offline sources passed replay. Independent decisions are pending.",
            "",
        ]
    return [
        *header,
        "Kept and missed refer to the 120B teacher with the same token allowance per action. Extra counts correct decisions the teacher missed. Each model uses its own chat template.",
        "",
        "| Tokens | File | Skill | Cases | Solved | Teacher | Kept | Missed | Extra |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
        *summary,
        "",
        "The first action on each of the 120 searches distinguishes a wrong lookup from an immediate answer. Registry and Archive include calls with the wrong key. Immediate answers omit a required lookup.",
        "",
        "| Tokens | File | Registry | Archive | Immediate answer | Invalid | Cutoff |",
        "|---:|---|---:|---:|---:|---:|---:|",
        *openings,
        "",
        "The next table follows the same decisions between two fixed files. Better, worse and tied count the six pairs of stations sharing a threshold and distractor observations. Teacher gains and losses count only cases the teacher solved.",
        "",
        "| Tokens | File | Reference | Skill | Gained | Lost | Better | Worse | Tied | Teacher gains | Teacher losses |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
        "Seconds include prompt preparation inside the generation call and exclude model startup and tool response time. Student buffers are server allocations. The teacher uses a separate engine and has no comparable buffer measurement.",
        "",
        "| Token limit | File | Actions | Generated tokens | Cutoffs | Seconds | MiB |",
        "|---:|---|---:|---:|---:|---:|---:|",
        *cost,
        "",
    ]
