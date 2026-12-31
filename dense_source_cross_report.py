"""Aggregate the isolated effect of the first action and the rest of the search."""

import dense_source_cross as x
import dense_source_isolated as iso
import dense_source_report as r
from followups import row
from width_study import read

TITLE = "### What happens when one file chooses the opening and another finishes?"


def compare(paths, other):
    calls = equal = changed = 0
    for group, control in zip(paths, other, strict=True):
        for a, b in zip(group, control, strict=True):
            if a["uid"] != b["uid"]:
                raise ValueError("Wrong episode")
            left, right = a["actions"], b["actions"]
            if left[0][0] in ("facts", "web"):
                calls += 1
                if left[0][:2] == right[0][:2]:
                    equal += 1
                    changed += left[1:] != right[1:]
    return calls, equal, changed


def unstable(paths, other):
    failures = set()
    for tag, bench, group, control in zip(
        ("A", "B"), (x.g.t.task, x.g), paths, other, strict=True
    ):
        for q, a, b in zip(bench.panel(), group, control, strict=True):
            if a["uid"] != q["uid"] or b["uid"] != q["uid"]:
                raise ValueError("Mixed questions")
            left, right = a["actions"], b["actions"]
            if (
                left[0][0] in ("facts", "web")
                and left[0][:2] == right[0][:2]
                and left[1:] != right[1:]
            ):
                kind = "Read " if q["need"] == "read" else "Search "
                failures.add((kind + tag, (q["name"], q["condition"], q["above"])))
    return failures


def limits(wide, gold, first, hits):
    target = wide & gold
    reachable = target & first
    if (hits & gold) - first:
        raise ValueError("Success without the correct first call")
    return [
        len(target),
        len(target - first),
        len(reachable),
        len(reachable - hits),
        len(target & hits),
        len((gold & hits) - target),
    ]


def ceiling(golds):
    rows = []
    docs = {arm: read(x.original(arm)) for arm in x.ARMS}
    scores = {arm: x.v.groups(doc, x.configuration(arm)) for arm, doc in docs.items()}
    for arm, doc in docs.items():
        _, decisions = r.prior.decision_audit(doc, scores[arm])
        first = {key for key, value in decisions.items() if value["first"]}
        for budget, teacher in zip((24, 768), golds, strict=True):
            rows.append(
                row(
                    arm,
                    budget,
                    *limits(
                        scores[x.D]["search"],
                        teacher["search"],
                        first,
                        scores[arm]["search"],
                    ),
                )
            )
    return [
        "Start with the searches solved by both wide Dual and the teacher. The first call needs the correct source and key for a minimal solution. A wrong opening puts the case beyond any subsequent repair under this scoring rule. Among reachable cases we count later failures and successes. Additional successes are teacher searches missed by Dual. These rows use unmodified paths from each file, with no exchange.",
        "",
        "| File | Teacher budget | Shared target | Wrong start | Reachable | Later loss | Kept | Additional |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def summary(results, golds):
    checks, rows, changes = [], [], []
    guarded = []
    catalogs = []
    for (a, b), (hits, doc) in results.items():
        paths = x.v.replay(doc, "direct")
        ref = x.v.replay(results[b, b][1], "direct")
        n, equal, changed = compare(paths, ref)
        excluded = unstable(paths, ref)
        if len(excluded) != changed:
            raise ValueError("Unmatched path counts")
        stable = hits["search"] - excluded
        separate = [
            sum(key[0] == "Search " + name for key in source)
            for source in (hits["search"], stable)
            for name in ("A", "B")
        ]
        if sum(separate[:2]) != len(hits["search"]) or sum(separate[2:]) != len(stable):
            raise ValueError("Catalog mismatch")
        catalogs.append(row(a, b, *separate))
        guarded.append(
            row(
                a,
                b,
                len(stable),
                *(len(stable & gold["search"]) for gold in golds),
                len(hits["reading"] - excluded),
            )
        )
        checks.append(row(a, b, n, equal, changed))
        _, decisions = r.prior.decision_audit(doc, hits)
        before = results[a, a][0]
        for budget, teacher in zip((24, 768), golds, strict=True):
            keys = teacher["search"]
            funnel = r.stages(keys, decisions)
            if funnel[-1] != len(hits["search"] & keys):
                raise ValueError("Search funnel mismatch")
            rows.append(
                row(a, b, budget, *funnel, len(hits["search"]), len(hits["reading"]))
            )
            for task in ("search", "reading"):
                changes.append(
                    row(
                        a,
                        b,
                        f"{task} · {budget}",
                        *r.broad.earlier.overlap(
                            teacher[task], before[task], hits[task]
                        ),
                    )
                )
    return [
        "The [first action exchange](ACTIVATIONS.md#does-changing-only-the-first-tool-action-rescue-the-rest-of-a-search) takes the first parsed decision from one saved run and executes its tool call again. If it requests a lookup, the second model continues from the resulting history. Invalid or terminal choices stand. Every step has 24 tokens. The controls with the same opener and finisher must repeat all original actions. These comparisons use two existing files for diagnosis and earn no deployment credit.",
        "",
        "Across all 240 episodes, continued counts the openings that requested a tool. Matched counts calls with the same source and key as the finishing file would choose for itself. Changed counts any disagreement in the subsequent path on those matched calls. The two-exchange file is called two.",
        "",
        "| Opener | Finisher | Continued | Matched calls | Changed after match |",
        "|---|---|---:|---:|---:|",
        *checks,
        "",
        "As a sensitivity check, remove credit whenever a matched call led to a different continuation, including a token count difference. We cannot measure that instability on novel histories from this comparison. Changed batching remains a possible source of variation.",
        "",
        "| Opener | Finisher | Searches /192 | Kept at 24 | Kept at 768 | Readings /48 |",
        "|---|---|---:|---:|---:|---:|",
        *guarded,
        "",
        "Separate the two offline catalogs. The last two columns repeat the check that withholds credit after a changed continuation on a matched call.",
        "",
        "| Opener | Finisher | A | B | A after check | B after check |",
        "|---|---|---:|---:|---:|---:|",
        *catalogs,
        "",
        "Follow the teacher's successful searches through correct opening, all necessary evidence and a minimal correct decision. The last two columns include all student successes among 192 searches and 48 supplied readings. They are independent of the teacher budget.",
        "",
        "| Opener | Finisher | Teacher budget | Teacher searches | Right opening | Sufficient evidence | Solved | All searches | All readings |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Count changes relative to letting the opening file finish its own work. The suffix gives the teacher budget.",
        "",
        "| Opener | Finisher | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
    ]


def report(teachers):
    if not x.original(x.X).exists():
        return []
    golds = teachers()
    lines = [TITLE, "", *ceiling(golds)]
    results = {
        pair: iso.checked(*pair) for pair in x.PAIRS if iso.marker(*pair).exists()
    }
    if not results:
        return [*lines, "The first-action exchanges are pending.", ""]
    return [*lines, *summary(results, golds)]
