"""Aggregate only, with all source selections and answers kept local."""

import evidence_choice as e
from followups import row

LABELS = {
    "teacher": "120B teacher",
    "parent-core": "Before training",
    e.TRAINED: "Trained Q4",
    e.SORTED: "Sorted file",
    **{k: e.codes.ARMS[a] for k, a in e.codes.KEYS.items()},
}
NEEDS = {
    "both": "Catalog and web",
    "catalog": "Catalog",
    "web": "Web",
    "read": "Read only",
}


def summary(rows, items=None):
    qs = e.questions() if items is None else items
    sets = {}
    for k in e.NEEDS:
        part = [(q, r) for q, r in zip(qs, rows, strict=True) if q["need"] == k]
        if len(part) != 24:
            raise ValueError("Incomplete evidence panel")
        first, sufficient, correct, minimal, cut = [
            {q["uid"] for q, r in part if r[key]}
            for key in ("first", "sufficient", "correct", "minimal", "cut")
        ]
        complete = {i for i in range(12) if {f"{k}-{i}-0", f"{k}-{i}-1"} <= minimal}
        sets[k] = (first, sufficient, correct, minimal, cut, complete)
    return sets


def report():
    totals, detail, links = [], [], []
    for mode, limit in e.pr.MODES.items():
        previous = {}
        for k, title in LABELS.items():
            if not e.marker(k, mode).is_file():
                continue
            rows = e.verify(k, mode)
            data = summary(rows)
            previous[k] = data
            source = (
                "parent-core"
                if k == e.TRAINED
                else e.TRAINED
                if k == e.SORTED
                else e.SORTED
                if k in e.codes.KEYS
                else None
            )
            common = set.intersection(*(x[-1] for x in data.values()))
            pairs = [len(x[-1]) for x in data.values()]
            totals.append(
                row(
                    limit,
                    title,
                    *pairs,
                    len(common),
                    sum(r["lookups"] for r in rows),
                    sum(r["cut"] for r in rows),
                )
            )
            for need, parts in data.items():
                detail.append(row(limit, title, NEEDS[need], *map(len, parts)))
                if source in previous:
                    parent = previous[source][need][-1]
                    after = parts[-1]
                    lost = (
                        len(previous["teacher"][need][-1] - after)
                        if "teacher" in previous
                        else "–"
                    )
                    links.append(
                        row(
                            limit,
                            LABELS[source],
                            title,
                            NEEDS[need],
                            len(parent & after),
                            len(parent - after),
                            len(after - parent),
                            lost,
                        )
                    )
    if not totals:
        return []
    out = [
        "## Can the model decide which records are missing?",
        "",
        "Use the same 12 exhibit cards and [USGS catalog](https://earthquake.usgs.gov/fdsnws/event/1/) snapshot for all models. [Vary the evidence already supplied](ACTIVATIONS.md#can-the-model-identify-which-source-is-missing) and let the model choose the calls. The system describes the tools without giving an order. Public source records were used previously. The four-way prompt comparison is new.",
        "",
        "Each pair requires correct answers to both opposite comparisons, with the correct card number and magnitude. Require exactly the missing calls in a justified order. All four requires success with all four starting records for the same exhibit. Calls and unfinished replies cover 96 decisions per file and budget.",
        "",
        "| Limit | Model | Both /12 | Catalog /12 | Web /12 | Read /12 | All four /12 | Calls | Cut |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "First requires the appropriate first action and argument, or an answer in the reading condition. Evidence counts decisions where the model obtained every missing record. It starts at 24 for the reading control. Correct counts grounded answers even with extra calls. Minimal excludes unnecessary calls. Pairs requires both minimal successes.",
        "",
        "| Limit | Model | Missing | First /24 | Evidence /24 | Correct /24 | Minimal /24 | Cut | Pairs /12 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *detail,
        "",
    ]
    if links:
        out.extend(
            [
                "Compare complete pairs. Missed counts teacher pairs lost at the same limit. A dash indicates a pending teacher run.",
                "",
                "| Limit | From | To | Missing | Kept | Lost | New | Missed |",
                "|---:|---|---|---|---:|---:|---:|---:|",
                *links,
                "",
            ]
        )
    return out
