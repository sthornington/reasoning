"""Replay matched tool decisions and summarize interventions without private records."""

from collections import Counter

import rule_anchor_errors as errors
import rule_anchor_trial as trial
from followups import row
from width_study import read

card = trial.card


def teacher(panel):
    if panel == "year":
        return trial.year.other.season.checked("teacher")[1]
    task = errors.g.t.task
    task.checked("teacher", "direct", keep_reading=True)
    return {
        "first": read(task.marker("teacher", "direct")),
        "second": errors.g.checked_run("teacher", "direct")[1],
    }


def comparisons(qs, rows, book, cat, limit=24):
    groups = {}
    for q, rec in zip(qs, rows, strict=True):
        if rec["uid"] != q["uid"]:
            raise ValueError("Unmatched action")
        key = q["name"], q["above"]
        condition = q["condition"]
        group = groups.setdefault(key, {})
        if condition in group:
            raise ValueError("Repeated decision")
        score = errors.e.score(q, rec["actions"], cat, limit, book)
        group[condition] = (q, rec["actions"][0][0], score["first"], score["minimal"])

    def compare(left, right, switch):
        result = [0] * 8
        for group in groups.values():
            a, verb, first, solved = group[left]
            b, _, other, complete = group[right]
            changed = {k for k in a if a[k] != b[k]}
            expect = {"others", "need"} if switch else {"observation"}
            if changed != expect | {"uid", "condition"}:
                raise ValueError("Decisions differ outside the evidence")
            for i, flag in enumerate(
                (
                    verb == "web",
                    first,
                    other,
                    first and other,
                    solved,
                    complete,
                    solved and complete,
                    not first and other,
                )
            ):
                result[i] += flag
        return result

    if len(groups) != 24:
        raise ValueError("Incomplete matched panel")
    if "absent" in next(iter(groups.values())):
        return {"No card": compare("absent", "other", False)}
    return {
        "No card": compare("neither", "wrong", False),
        "Given card": compare("card", "mismatch", False),
        "Add card": compare("neither", "card", True),
    }


def database_calls(inputs, doc):
    """Partition the first action on trials requiring a database lookup."""
    counts = Counter()
    for label, (qs, book, cat) in zip(("first", "second"), inputs, strict=True):
        seen = set()
        for q, rec in zip(qs, doc[label]["rows"], strict=True):
            if q["uid"] != rec["uid"] or q["uid"] in seen:
                raise ValueError("Unmatched database trial")
            seen.add(q["uid"])
            if errors.e.NEEDS[q["need"]][:1] != ("facts",):
                continue
            actions = rec["actions"]
            score = errors.e.score(q, actions, cat, 24, book)
            kind = actions[0][0]
            counts["correct" if score["first"] else kind] += 1
            counts["solved"] += score["minimal"]
    return [
        counts[k]
        for k in ("correct", "facts", "web", "answer", "invalid", "cutoff", "solved")
    ]


def openings():
    lines = []
    for panel in trial.live.PANELS:
        done = [
            a
            for a in (
                *trial.budget.ARMS,
                *trial.local.ARMS,
                *trial.handoff.ARMS,
                *trial.mix.ARMS,
                *trial.center.ARMS,
                *trial.contrast.ARMS,
                *trial.port.ARMS,
                *trial.groups.ARMS,
                *trial.gates.ARMS,
                *trial.pull.ARMS,
                *trial.sites.ARMS,
                *trial.slope.ARMS,
                *trial.calc.ARMS,
                *trial.tradeoff.ARMS,
                *trial.paired.ARMS,
                *trial.spaces.ARMS,
                *trial.math_guard.ARMS,
                *trial.compact.ARMS,
                *trial.compact_math.ARMS,
                *trial.vote.ARMS,
            )
            if trial.marker(a, panel).is_file()
        ]
        if not done:
            continue
        inputs = errors.panels(panel)
        for name in ("teacher", "during", "slice", "shield", *done):
            # The preceding deployment comparisons validate each student record.
            doc = (
                teacher(panel)
                if name == "teacher"
                else read(trial.marker(name, panel))["data"]
            )
            counts = database_calls(inputs, doc)
            if sum(counts[:-1]) != 144 or counts[-1] > counts[0]:
                raise ValueError("Incomplete database breakdown")
            lines.append(row(panel, name, *counts))
    if not lines:
        return []
    return [
        "### What replaced the first database call?",
        "",
        "Each row covers 144 cases requiring the database first, with 24 tokens per action. Direct combines two catalogs. Year counts two wordings of the same questions separately. The first six counts partition the opening replies. Wrong key means a valid database request for a different card. Web counts any archive request. Answer means an immediate verdict. Invalid and Cutoff distinguish rejected output from hitting the reply limit. Solved requires the complete sequence and the correct supported decision.",
        "",
        "| Panel | File | Right call | Wrong key | Web | Answer | Invalid | Cutoff | Solved |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def outcomes():
    if not trial.marker(card.PARENT, "direct").exists():
        return []
    lines = []
    for panel in trial.live.PANELS:
        inputs = errors.panels(panel)
        for name in (
            "teacher",
            trial.narrow.PARENT,
            *trial.narrow.DOUBLE,
            *card.ARMS,
            *trial.keep.ARMS,
        ):
            if name == "teacher":
                doc = teacher(panel)
            else:
                path = trial.marker(name, panel)
                if not path.exists():
                    continue
                # The companion behavioral tables check each signed record and deployment.
                doc = read(path)["data"]
            for label, (qs, book, cat) in zip(("first", "second"), inputs, strict=True):
                groups = comparisons(qs, doc[label]["rows"], book, cat)
                for title, counts in groups.items():
                    lines.append(row(panel, label, name, title, *counts))
    return [
        "### What changes the opening tool request?",
        "",
        "Each row pairs 24 decisions by topic and threshold direction at 24 tokens per action. For No card and Given card, A has no measurement and B adds an unrelated one. The required first request stays the same, database without the card and web with it. For Add card, neither side has a measurement. B provides the card, so the required request switches from database to web. Direct uses two different catalogs. Year tests two wordings on the same topics.",
        "",
        "Web A counts initial web calls regardless of argument. First requires both the correct tool and the right argument. B only counts first requests correct only on B. Solved also requires the exact action sequence, verdict and supporting details. Both requires the same decision to pass on A and B.",
        "",
        "| Panel | Set | File | Pair | Web A | First A | First B | First both | Solved A | Solved B | Solved both | First B only |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def diagnostics():
    if not card.DONE.exists():
        return []
    data = card.checked()
    sites, tests, native = [], [], []
    for r in data["sites"]:
        if r["fit"] is None:
            continue
        sites.append(
            row(
                r["site"],
                f"{r['predicted']:.3f}",
                *(f"{x:.3f}" for x in r["fit"]),
                *([f"{x:.3f}" for x in r["check"]] if r["check"] else ["—"] * 3),
                *([f"{x:.5f}" for x in r["norms"]] if r["check"] else ["—"] * 3),
            )
        )
    for name in (card.PARENT, *card.ARMS):
        for j, split in enumerate(("Fit", "Check")):
            d = data["diagnostics"][name][j]
            tests.append(
                row(
                    split,
                    name,
                    d["missing"][0],
                    *(d[k][2] for k in card.KINDS[:2]),
                    *(n for pair in d["pairs"] for n in pair),
                )
            )
            if name != card.PARENT:
                stats = data["files"][name]["native"][4 * j : 4 * j + 4]
                count, changed, old, new = map(sum, zip(*stats, strict=True))
                native.append(
                    row(
                        split,
                        name,
                        count,
                        changed,
                        f"{old / count:.6f}",
                        f"{new / count:.6f}",
                    )
                )
    return [
        "### Can an activation change become a selective weight edit?",
        "",
        "The [card lookup test](ACTIVATIONS.md#can-the-narrower-student-tell-when-it-needs-the-exhibit-card) changes four layers within Shield's existing adapter. Eight finalists are shown. Cap is the predicted increase in the database minus web logit at the maximum displacement. The actual step targets at most two logits. Plus and minus report the measured changes in that margin at opposite displacements. Half their difference ranked sites on Fit. Check repeats the intervention only on the selected four. The final columns are the norms of the resulting weight changes after rounding.",
        "",
        "| Layer | Cap | Fit + | Fit − | Fit half | Check + | Check − | Check half | Needed | Either | Present |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *sites,
        "",
        "Each group shows the same question with and without a database card. Needed targets a missing card, Either ignores the card and Present targets a supplied card. All three request a change only when no measurement is visible. The first two counts test complete responses with no measurement. Each remaining pair requires both card states to pass, first on the opening token and then on the complete response including stop. An applicable measurement with a card requires a verdict. The preceding correct tokens are supplied throughout. These are six fit topics and six separate check topics.",
        "",
        "| Split | File | Groups | No card | Card | Empty start | Full | Unrelated start | Full | Applicable start | Full |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *tests,
        "",
        "Changes count disagreements with Shield on native calculation prefixes. Loss is in nats per response token. Each split uses four calculations.",
        "",
        "| Split | File | Positions | Changes | Shield loss | Edited loss |",
        "|---|---|---:|---:|---:|---:|",
        *native,
        "",
    ]
