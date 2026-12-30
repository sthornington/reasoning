"""Demand correct tool switches with and without an unrelated measurement."""

import rule_narrow_report as report
from followups import row
from width_study import read

t = report.trial
CONDITIONS = ("neither", "card", "wrong", "mismatch")


def states(qs, rows, book, cat, limit=24):
    # Check the same two within-display comparisons as the earlier study.
    report.comparisons(qs, rows, book, cat, limit)
    groups = {}
    for q, rec in zip(qs, rows, strict=True):
        name = q["condition"]
        if name not in CONDITIONS:
            continue
        key = q["name"], q["above"]
        score = report.errors.e.score(q, rec["actions"], cat, limit, book)
        kind, target = rec["actions"][0][:2]
        repeated = kind == "facts" and target == q["name"]
        groups.setdefault(key, {})[name] = (
            q,
            score["first"],
            score["minimal"],
            repeated,
        )
    if len(groups) != 24:
        raise ValueError("Incomplete switch coverage")
    for g in groups.values():
        a, b, c, d = (g[k][0] for k in CONDITIONS)
        changes = {k for k in c if c[k] != d[k]}
        if [q["need"] for q in (a, b, c, d)] != ["both", "web"] * 2 or changes != {
            "uid",
            "condition",
            "need",
            "others",
        }:
            raise ValueError("Unmatched card intervention")
    return groups


def joint(blocks):
    if not blocks or any(set(g) != set(blocks[0]) for g in blocks):
        raise ValueError("Missing decisions")
    masks = []
    for key in blocks[0]:
        for other in blocks[1:]:
            for k in CONDITIONS:
                a = blocks[0][key][k][0]
                b = other[key][k][0]
                if a.keys() != b.keys() or {j for j in a if a[j] != b[j]} != {"q"}:
                    raise ValueError("Other wording changed evidence")

        def passed(conditions, idx, key=key):
            return all(group[key][k][idx] for group in blocks for k in conditions)

        masks.append(
            [
                passed(pair, idx)
                for idx in (1, 2)
                for pair in (CONDITIONS[:2], CONDITIONS[2:], CONDITIONS)
            ]
        )
    return list(map(sum, zip(*masks, strict=True)))


def redundant(block):
    """Count within-question transitions when the requested card is already supplied."""
    totals = []
    for group in block.values():
        empty, distractor = group["card"], group["mismatch"]
        changed = {k for k in empty[0] if empty[0][k] != distractor[0][k]}
        if changed != {"uid", "condition", "observation"} or any(
            v[0]["need"] != "web" or (v[1] and v[3]) for v in (empty, distractor)
        ):
            raise ValueError("Invalid supplied-card comparison")
        totals.append(
            (
                empty[1],
                distractor[1],
                empty[3],
                distractor[3],
                empty[1] and distractor[3],
                empty[3] and distractor[1],
                empty[2] and distractor[3],
                group["wrong"][1] and distractor[3],
            )
        )
    if not totals:
        raise ValueError("Missing supplied-card decisions")
    return list(map(sum, zip(*totals, strict=True)))


def adapter_controls(panel):
    """Check the adapter-only contrast and an exact repeat without the update."""
    baseline = read(t.reference(panel))
    repeat = read(t.marker(t.RESET, panel))
    if (
        baseline["config"].get("adapter") is not None
        or repeat["config"].get("adapter") is not None
        or any(
            baseline["data"][key]["rows"] != repeat["data"][key]["rows"]
            for key in ("first", "second")
        )
    ):
        raise ValueError("Original trials failed to repeat")
    prior = repeat["config"].copy()
    if prior.pop("method", None) != "intact-restored":
        raise ValueError("Missing rollback label")
    for name in t.ARMS:
        cfg = read(t.marker(name, panel))["config"]
        if cfg.keys() != prior.keys() or {k for k in cfg if cfg[k] != prior[k]} != {
            "adapter",
            "role",
        }:
            raise ValueError("Different adapter conditions")
    return (t.RESET, *t.ARMS, "bare")


def outcomes():
    lines, repeats = [], []
    for panel in t.live.PANELS:
        done = [
            n
            for n in (
                *t.local.ARMS,
                *t.handoff.ARMS,
                *t.mix.ARMS,
                *t.center.ARMS,
                *t.contrast.ARMS,
                *t.port.ARMS,
                *t.groups.ARMS,
                *t.gates.ARMS,
                *t.pull.ARMS,
                *t.sites.ARMS,
                *t.slope.ARMS,
                *t.calc.ARMS,
                *t.tradeoff.ARMS,
                *t.paired.ARMS,
                *t.spaces.ARMS,
                *t.math_guard.ARMS,
                *t.compact.ARMS,
                *t.compact_math.ARMS,
                *t.vote.ARMS,
            )
            if t.marker(n, panel).is_file()
        ]
        if not done:
            continue
        inputs = report.errors.panels(panel)
        for name in dict.fromkeys(
            (
                "teacher",
                *adapter_controls(panel),
                "slice",
                "shield",
                t.local.PARENT,
                *done,
            )
        ):
            doc = (
                report.teacher(panel)
                if name == "teacher"
                else read(t.marker(name, panel))["data"]
            )
            blocks = []
            for label, (qs, book, cat) in zip(("first", "second"), inputs, strict=True):
                if panel == "direct" and label == "first":
                    continue
                blocks.append(states(qs, doc[label]["rows"], book, cat))
                repeats.append(row(panel, label, 24, name, *redundant(blocks[-1])))
            lines.append(row(panel, 24, name, *joint(blocks)))
        if panel == "direct":
            import rule_transfer_work as work
            from rule_transfer_pairs import teacher

            qs, book, cat = inputs[1]
            for name in ("teacher", "during", *work.PACKED):
                if name == "teacher":
                    work.work.target(work.work.MODE)
                    doc = teacher(work.work.MODE)
                else:
                    if not work.marker(name).is_file():
                        continue
                    work.checked(name)
                    doc = read(work.marker(name))["data"]
                block = states(qs, doc["second"]["rows"], book, cat, 768)
                lines.append(row(panel, 768, name, *joint([block])))
                repeats.append(row(panel, "second", 768, name, *redundant(block)))
    if not lines:
        return []
    return [
        "### Does the deployed model switch sources when the card appears?",
        "",
        "Each row covers 24 decisions paired by topic and threshold direction. Without the card, the opening call must fetch it from the database. With the card, it must request the correct month from the archive. Empty tests both displays without a measurement. Distractor repeats both displays with an unrelated measurement. All requires both switches on the same decision. The last three columns also require completing each search with the correct verdict and support.",
        "",
        "Direct uses the second catalog, which has all four displays. Year requires each success under two wordings, so All checks eight actions or eight complete searches per decision. Tokens is the per-action limit. At 768 both models may deliberate. This exploratory check reuses the deployment trials.",
        "",
        "| Panel | Tokens | File | First empty | First distractor | First all | Solved empty | Solved distractor | Solved all |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "### Does an unrelated measurement trigger a redundant database request?",
        "",
        "The correct card is already present on both sides of each of 24 comparisons. Only an unrelated measurement is added. Archive means the exact required archive request. Repeat means asking the database for the card already shown. Other replies can fail both tests. Lost completions counts cases solved before the addition that then begin with Repeat. Both database counts a correct request with the card absent and the same redundant request when supplied, both with the unrelated measurement present.",
        "",
        "Direct uses the second catalog. Year lists the two wordings separately. The two directions of a threshold reuse a topic. Restored exactly repeated the unadapted model's actions. Plain, After, During and Shuffled change only its adapter and run labels. These are descriptive comparisons on existing runs. Changing the token budget also changes the instructions.",
        "",
        "| Panel | Wording | Tokens | File | Archive before | Archive after | Repeat before | Repeat after | Archive to repeat | Repeat to archive | Lost completions | Both database |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *repeats,
        "",
    ]
