"""Count both answers before a fixed deadline, without guessing an earlier answer."""

from collections import Counter, defaultdict

import dense_joint_report as bridge
from followups import row
from width_study import read

j, d, t = bridge.j, bridge.d, bridge.t
CAPS = (64, 128, 256, 384, 512, 640, 768)
START = "**When do the adapter gains arrive?**"


def paired(docs, domain=None):
    out = []
    keys = None
    for doc in docs:
        counts = defaultdict(list)
        unique = set()
        for v in doc["rows"]:
            if (
                domain is None
                and v["domain"] == "evidence"
                or domain is not None
                and domain != v["domain"]
            ):
                continue
            i = v["uid"]
            if (
                i in unique
                or not 0 < v["length"] <= CAPS[-1]
                or (v["correct"] and not v["done"])
            ):
                raise ValueError("Bad completion")
            unique.add(i)
            counts[i.rsplit("-", 1)[0]].append(v)
        if (
            not counts
            or any(
                len(z) != 2 or z[0]["domain"] != z[1]["domain"] for z in counts.values()
            )
            or keys is not None
            and keys != unique
        ):
            raise ValueError("Missing question or unmatched orders")
        keys = unique
        out.append(counts)
    if not out:
        raise ValueError("Missing orders")
    return {k: [v for d in out for v in d[k]] for k in out[0]}


def budget(groups, cap):
    done = {
        k
        for k, vs in groups.items()
        if all(v["done"] and v["length"] <= cap for v in vs)
    }
    solved = {k for k in done if all(v["correct"] for v in groups[k])}
    tokens = sum(min(v["length"], cap) for vs in groups.values() for v in vs)
    return done, solved, tokens


def table(w, m, docs, gold, expected):
    groups = paired(docs)
    if len(groups) != 96 or budget(groups, CAPS[-1])[1] != expected["unaided"]:
        raise ValueError("Changed pair scoring")
    lines = []
    for cap in CAPS:
        done, success, cost = budget(groups, cap)
        lines.append(
            row(
                w,
                m,
                cap,
                len(done),
                len(success),
                len(success & gold["unaided"]),
                len(success & gold["draw 1"]),
                len(success & gold["draw 2"]),
                f"{cost / len(docs):g}",
            )
        )
    return lines


def endings(w, m, docs, gold, solved):
    counts = defaultdict(list)
    doc = docs["first"]
    calls = [z for _, batch in doc["calls"] for z in batch]
    for v, (n, state) in zip(doc["rows"], calls[: len(doc["rows"])], strict=True):
        if n != v["length"]:
            raise ValueError("Mismatched token counts")
        if v["domain"] == "evidence":
            continue
        counts[v["uid"].rsplit("-", 1)[0]].append((v["domain"], state))
    if len(counts) != 96 or any(len(z) != 2 for z in counts.values()):
        raise ValueError("Missing pair")
    lines = []
    for domain in ("unaided", "balance", "order", "logic", "riddle", "rule", "grid"):
        sample = {
            k: [state for _, state in reps]
            for k, reps in counts.items()
            if domain == "unaided" or reps[0][0] == domain
        }
        hits = gold["unaided"] & solved & sample.keys()
        states = Counter(s for vs in sample.values() for s in vs)
        limits = Counter(sample[k].count("limit") for k in hits)
        if len(sample) != (96 if domain == "unaided" else 16) or set(states) - {
            "closed",
            "limit",
            "early",
        }:
            raise ValueError("Changed stopping policy")
        lines.append(
            row(
                w,
                m,
                domain,
                states["closed"],
                states["limit"],
                states["early"],
                len(hits),
                limits[0],
                limits[1],
                limits[2],
            )
        )
    return lines


def game_stage(game, case):
    buttons, mapping, target = case
    if len(game["moves"]) < 2:
        return "zero" if not game["moves"] else "one"
    if not game["done"]:
        return "unfinished"
    expected = "".join(buttons[mapping.index(c)] for c in target)
    if (game["final"] == expected) != game["correct"]:
        raise ValueError("Wrong game order")
    if game["correct"]:
        return "exact"
    compact = game["final"].replace(" ", "")
    if compact == expected:
        return "spaces"
    if len(compact) == len(expected) and set(compact) <= set(buttons):
        return "wrong"
    return "other"


def games(w, m, cases, runs, previous=None):
    def classify(records):
        values = []
        for i, case in enumerate(cases):
            x, z = [game_stage(doc[2][str(i)], case) for doc in records.values()]
            values.append(x if x == z else "disagree")
        return values

    values = classify(runs)
    groups = [("all", values)]
    if previous is not None:
        old = classify(previous)
        groups.append(
            (
                "lost from parent",
                [
                    x
                    for x, y in zip(values, old, strict=True)
                    if x != "exact" and y == "exact"
                ],
            )
        )
    columns = (
        "zero",
        "one",
        "unfinished",
        "exact",
        "spaces",
        "wrong",
        "other",
        "disagree",
    )
    return [
        row(w, m, label, len(v), *(v.count(c) for c in columns)) for label, v in groups
    ]


def game_table(rows):
    return [
        "Game audit after inspecting the replies. Official scoring requires the exact three letters. Zero and one count legal exploratory moves before a failed test. Unfinished means the final response timed out. Spaces counts extra matches when removing only ordinary spaces. Wrong means a legal sequence of buttons in the wrong order or with wrong choices after removing spaces. Other includes invalid strings. Disagree means the two orders fall into different categories. The second line for a narrower file restricts the audit to strict wins lost from its wider counterpart.",
        "",
        "| Width | File | Subset | Games | Zero | One | Unfinished | Exact | Spaces | Wrong | Other | Disagree |",
        "|---|---|---|" + "---:|" * 9,
        *rows,
        "",
    ]


def report():
    if not t.marker(j.WIDE, j.JOINT).exists():
        return []
    study = d.draw()
    bench = study.suite()
    inputs = bench.dataset()
    qs = inputs[0][0]
    draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
    gold = bridge.old.prior.earlier.split(bench.teacher(inputs), draws)
    rows = table("120B", "teacher", [read(d.TEACHER)], gold, gold)
    ending = []
    parents = {}
    stages = []
    for w in j.WIDTHS:
        for m in ("original", *j.ARMS[:-1]):
            if m == "original":
                _, runs, docs = study.runner().checked(d.KEY, w, inputs)
            elif t.marker(w, m).is_file():
                _, runs, docs = t.runner().checked(w, m, inputs)
            else:
                continue
            scores, _, _ = bridge.old.audit.result(runs, docs, draws)
            stages.extend(games(w, m, inputs[0][1], runs, parents.get(m)))
            if w == j.WIDE:
                parents[m] = runs
            rows.extend(table(w, m, list(docs.values()), gold, scores))
            ending.extend(endings(w, m, docs, gold, scores["unaided"]))
    return [
        START
        + " This exploratory replay counts 96 unaided pairs. A student must finish both answers before the per-answer limit in both orders. The teacher ran once. Keep, D1 and D2 count overlap with the 120B teacher at its original full allowance throughout. Tokens are the sum across the 192 prompts, clipped at the limit and averaged over orders. Truncation earns no credit. This cannot predict how the model would answer if explicitly told to be brief. Token counts across tokenizers are descriptive.",
        "",
        "| Width | File | Limit | Finished | Solved | Keep | D1 | D2 | Tokens |",
        "|---|---|" + "---:|" * 7,
        *rows,
        "",
        "On the first pass count individual prompts by how work ended. Closed is voluntary. Limit means the controller supplied the transition. Early means the model tried to end its reply before the transition. The last three columns split paired teacher successes retained in both orders by the number of limit transitions on the first pass. These groups are defined after generation.",
        "",
        "| Width | File | Skill | Closed | Limit | Early | Kept | Neither | One | Both |",
        "|---|---|---|" + "---:|" * 7,
        *ending,
        "",
        *game_table(stages),
    ]
