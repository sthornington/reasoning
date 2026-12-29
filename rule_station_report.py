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


OUTCOMES = (
    "correct",
    "early",
    "tool",
    "key",
    "extra",
    "cutoff",
    "invalid",
    "citation",
    "verdict",
    "both",
)


def first_error(case, actions, catalog):
    required = s.e.NEEDS[case["need"]]
    for i, (kind, key, _) in enumerate(actions):
        if kind in ("invalid", "cutoff"):
            return kind
        if i < len(required):
            if kind == "answer":
                return "early"
            if kind != required[i]:
                return "tool"
            if key != s.e.keys(case)[kind]:
                return "key"
        elif kind in ("facts", "web"):
            return "extra"
        elif kind == "answer":
            verdict, card, value = key.split()
            ok = verdict == s.e.target(case, catalog)
            linked = (
                card == case["card"]
                and float(value) == catalog[case["month"]]["magnitude"]
            )
            return (
                ("correct" if linked else "citation")
                if ok
                else ("verdict" if linked else "both")
            )
        else:
            raise ValueError("Unrecognized action")
    raise ValueError("Incomplete action history")


def failures(cases, book, groups, rows):
    by_task = {"Searches": Counter(), "Reading": Counter()}
    for q, r in zip(cases, rows, strict=True):
        kind = "Reading" if q["need"] == "read" else "Searches"
        label = first_error(q, r["actions"], book.catalog)
        uid = (q["name"], q["condition"], q["above"])
        if (uid in groups[kind][1]) != (label == "correct") or q["uid"] != r["uid"]:
            raise ValueError("Failure attribution disagrees with official score")
        by_task[kind][label] += 1
    return by_task


def budget_comparison(short, long):
    counts = []
    for name, groups in long.items():
        for kind, (n, after) in groups.items():
            total, before = short[name][kind]
            if n != total or len(before | after) > n:
                raise ValueError("Unmatched budget")
            counts.append(
                row(
                    name,
                    kind,
                    n,
                    len(before & after),
                    len(before - after),
                    len(after - before),
                    n - len(before | after),
                )
            )
    return counts


def shared_openings(guided, book):
    rows = []
    for arm, scores in guided.items():
        for ref in BASES[arm]:
            if ref not in guided:
                continue
            base = guided[ref]
            a, b = base["Searches"][1], scores["Searches"][1]
            x, y = base["Opening"][1], scores["Opening"][1]
            if not a <= x or not b <= y:
                raise ValueError("Search without correct opening")
            groups = [
                {uid for uid in a | b if uid[0] in book.TOPICS[i : i + 2]}
                for i in range(0, 12, 2)
            ]
            rows.append(
                row(
                    arm,
                    ref,
                    *comparison(groups, a, b),
                    len(x & y),
                    len((b - a) & x),
                    len((a - b) & y),
                )
            )
    if not rows:
        return []
    return [
        "With the same Guided setting, gains and losses compare completed searches between files. Better, worse and tied count station groups. Shared counts cases with a correct first request in both files. The last two columns restrict gains and losses to those cases. This is a breakdown by observed behavior, which can itself change after editing.",
        "",
        "| File | Reference | Gained | Lost | Better | Worse | Tied | Shared | Gained after opening | Lost after opening |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def instructions(budgets, cases, book):
    import rule_station_cue as cue

    gaps, speeds, diagnosis = [], [], []
    guided = {}
    for arm in s.ARMS:
        table = {k: v[arm] for k, v in budgets.items() if arm in v}
        for key in cue.MODES:
            if arm not in cue.ROLES[key] or not cue.marker(arm, key).exists():
                continue
            scores, data = cue.checked(arm, key)
            if key == cue.ADDED:
                guided[arm] = scores
            table[key] = scores
            actions = [t for r in data["rows"] for t in r["actions"]]
            speeds.append(
                row(
                    arm,
                    key,
                    len(actions),
                    sum(t[2] for t in actions),
                    f"{data['seconds']:.2f}",
                    f"{sum(data['buffers'].values()):,.2f}",
                )
            )
            for kind, hist in failures(cases, book, scores, data["rows"]).items():
                diagnosis.append(row(arm, key, kind, *(hist[k] for k in OUTCOMES)))
        for left, right in (
            ("direct", cue.ADDED),
            (cue.REMOVED, "deliberating"),
            ("direct", cue.REMOVED),
            (cue.ADDED, "deliberating"),
        ):
            if left not in table or right not in table:
                continue
            teacher = budgets[cue.MODES.get(right, right)][s.TEACHER]
            for skill in (
                "Searches",
                "Opening",
                "Search pairs",
                "Reading",
                "Reading pairs",
                "Correct allowing extra",
            ):
                x, y = table[left][skill][1], table[right][skill][1]
                wins = teacher[skill][1]
                gaps.append(
                    row(
                        arm,
                        left,
                        right,
                        skill,
                        len(x),
                        len(y),
                        len(y - x),
                        len(x - y),
                        len(y & wins),
                        len(wins - y),
                    )
                )
    if not gaps:
        return []
    return [
        "### Does extra guidance change when the model searches?",
        "",
        "The [instruction control](ACTIVATIONS.md#is-it-the-instruction-or-the-opportunity-to-work-that-changes-station-searches) changes the same files on the same station records. Direct and Guided both allow 24 tokens with the work field closed. Unguided and Deliberating both allow 768 with the field open. Only Guided and Deliberating include the extra student guidance. Kept and missed compare the second setting with the 120B teacher at its token limit.",
        "",
        "| File | From | To | Task | Before | After | Gained | Lost | Kept | Missed |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *gaps,
        "",
        "This is the same first-error decomposition as above. Counts include 120 searches and 24 reading controls per setting.",
        "",
        "| File | Setting | Task | Solved | Early | Tool | Key | Extra | Cutoff | Invalid | Citation | Verdict | Both |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *diagnosis,
        "",
        "| File | Setting | Actions | Tokens | Seconds | MiB |",
        "|---|---|---:|---:|---:|---:|",
        *speeds,
        "",
        *shared_openings(guided, book),
    ]


def report():
    import rule_station_time_report as timing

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
    errors = []
    budgets = {mode: {} for mode in s.MODES}
    for mode in s.MODES:
        budget = s.e.pr.MODES[mode]
        if not s.marker(s.TEACHER, mode).exists():
            continue
        values = budgets[mode]
        for arm in s.roles(mode):
            if not s.marker(arm, mode).exists():
                continue
            groups, data = s.checked(arm, mode)
            values[arm] = groups
            for kind, hist in failures(cases, book, groups, data["rows"]).items():
                errors.append(row(budget, arm, kind, *(hist[k] for k in OUTCOMES)))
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
        "Each row partitions the cases by their first departure from the required sequence. Early submits an answer too soon. Tool chooses the other source. Key requests a wrong record from the right source. Extra attempts a lookup after sufficient evidence. Citation and Verdict refer to errors in the supporting numbers and the decision respectively. Both means both kinds of error. A later correction cannot change the first departure.",
        "",
        "| Tokens | File | Task | Solved | Early | Tool | Key | Extra | Cutoff | Invalid | Citation | Verdict | Both |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *errors,
        "",
        "The same cases are scored at 24 and 768 tokens per action. The longer setting enables teacher thinking. It also adds the student’s reasoning guidance and opens its work field. This comparison cannot isolate the effect of extra tokens alone.",
        "",
        "| File | Task | Cases | Both | Short only | Long only | Neither |",
        "|---|---|---:|---:|---:|---:|---:|",
        *budget_comparison(budgets["direct"], budgets["deliberating"]),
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
        *instructions(budgets, cases, book),
        *timing.report(budgets, cases, book),
    ]
