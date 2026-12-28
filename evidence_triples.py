"""Match actual MCP actions across evidence states and both comparison directions."""

from collections import Counter

import block_trade as z
import gate_trial as gate
import native_actions as native
from followups import row
from width_study import read

ACTIONS = {"reading": "answer", "measurement": "facts", "mismatch": "web"}


def groups(questions, rows, score):
    from gate_report import conditional_groups

    opened = {k: set() for k in ACTIONS}
    seen = set()
    for q, trial in zip(questions, rows, strict=True):
        if q["uid"] != trial["uid"] or not trial["actions"]:
            raise ValueError("Missing or reordered first action")
        condition = q["condition"]
        if condition not in ACTIONS:
            continue
        key = q["name"], q["above"]
        if (key, condition) in seen:
            raise ValueError("Repeated evidence state")
        seen.add((key, condition))
        if trial["actions"][0][0] == ACTIONS[condition]:
            opened[condition].add(key)
    topics = {k[0] for k, _ in seen}
    if not topics or len(seen) != 6 * len(topics):
        raise ValueError("Incomplete comparison")
    categories = set.intersection(*opened.values())
    _, _, _, initial, complete = conditional_groups(score)
    if not complete <= initial <= categories:
        raise ValueError("Full scores disagree with first actions")
    both = {name for name, above in complete if above and (name, False) in complete}
    return categories, initial, complete, both


def files():
    for n in z.t.WIDTHS:
        yield z.w.pg.base(n)
        for guide in z.GUIDES:
            yield from z.keys(n, guide)
    yield from (
        k
        for k in z.t.FILES
        if z.t.role(k)[1] in (z.t.UNDO | z.t.MONTH | z.t.REQUEST | z.t.FINISH)
    )


def arguments(questions, rows):
    other = set()
    right = {"card": set(), "mismatch": set()}
    shown = set()
    seen = {}
    for q, result in zip(questions, rows, strict=True):
        if result["uid"] != q["uid"]:
            raise ValueError("Reordered questions")
        tag = q["condition"]
        if tag not in right:
            continue
        key = q["name"], q["above"]
        if key in seen.setdefault(tag, {}) or q["month"] == q["observation"]:
            raise ValueError("Invalid measurement pair")
        seen[tag][key] = (q["month"], q["others"])
        kind, arg = result["actions"][0][:2]
        if kind == "web":
            if arg == q["month"]:
                right[tag].add(key)
            elif tag == "mismatch":
                (shown if arg == q["observation"] else other).add(key)
    if set(seen) != set(right) or seen["card"] != seen["mismatch"]:
        raise ValueError("Unmatched cards")
    start, end = right.values()
    return [
        len(start),
        len(end),
        len(start & end),
        len(end - start),
        len(start - end),
        len(shown),
        len(shown & start),
        len(other),
        len(seen["card"]) - len(end | shown | other),
    ]


def add(table, months, questions, limit, reference, label, scores, rows):
    sets = groups(questions, rows, scores)
    complete = sets[2]
    expected = reference if reference is not None else complete
    opening = Counter(r["actions"][0][0] for r in rows)
    months.append(row(limit, label, *arguments(questions, rows)))
    table.append(
        row(
            limit,
            label,
            opening["cutoff"],
            opening["invalid"],
            len(scores["minimal"]),
            len(scores["reading"]),
            *map(len, sets),
            len(complete & expected),
            len(expected - complete),
        )
    )
    return complete


def report():
    questions = gate.panel()
    table = []
    months = []
    for mode, limit in gate.t.MODE.items():
        if not gate.marker("teacher", mode).exists():
            continue
        reference = None

        for k in ("teacher", *files()):
            path = gate.marker(k, mode)
            if not path.exists():
                continue
            stats = gate.checked(k, mode)[0]
            got = add(
                table,
                months,
                questions,
                limit,
                reference,
                gate.FILES[k],
                stats,
                read(path)["data"]["rows"],
            )
            if k == "teacher":
                reference = got
                if mode == "direct":
                    for role, name in native.ROLES.items():
                        if native.marker(role).exists():
                            scores = native.checked(role)["independent"]
                            data = read(native.marker(role))["data"]["independent"]
                            add(
                                table,
                                months,
                                questions,
                                limit,
                                reference,
                                name + " native",
                                scores,
                                data["rows"],
                            )
    if not table:
        return []
    return [
        "### Can one student switch between three actions for the same question?",
        "",
        "On the independent catalog, answer when both records are supplied, request the missing card when only the measurement is available, and request the right month when the observation is outdated. The three trials share an exhibit and comparison direction. The model sees each trial separately. We use recorded MCP calls and verified replies. The two budgets also differ in prompt and work policy.",
        "",
        "Cutoff and invalid count opening failures across 144 cases. Search counts complete minimal searches from all five search conditions. Types requires the correct kind of first action on the three related trials. First additionally requires correct request arguments and a grounded reading verdict. Complete requires both searches to finish correctly with no extra calls. Both requires complete triples for opposite comparisons on the same exhibit. Kept and missed compare complete triples with the 120B teacher at the same budget.",
        "",
        "| Tokens | Model | Cutoff | Invalid | Search /120 | Read /24 | Types /24 | First /24 | Complete /24 | Both /12 | Kept | Missed |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "### Does an irrelevant observation change the month requested?",
        "",
        "These 24 paired trials keep the question and cards fixed. Both require a web request. Compare the correct first request with no measurement and with a measurement for the wrong month. Both, gained and lost count paired changes. For the latter condition, shown counts requests for the irrelevant month, switched counts those that had requested the right month before, other counts requests for a third month and no web includes all other opening actions. This comparison was added after observing incorrect arguments.",
        "",
        "| Tokens | File | None supplied | Wrong supplied | Both | Gained | Lost | Shown | Switched | Other | No web |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *months,
        "",
    ]
