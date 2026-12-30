"""Does the effect on the internal trajectory predict which actions survive?"""

from collections import Counter

import dense_scale_pairs as pairs
import dense_tile_lookup as u
from followups import row
from width_study import read

b, t, g = u.b, u.t, pairs.g
FIRST_FAILURE = ("source", "key", "answer", "format")


def starts(stages):
    if set(stages.values()) - set(pairs.audit.CODES):
        raise ValueError("Unclassified action")
    return {k for k, stage in stages.items() if stage not in FIRST_FAILURE}


def openings(path, hits, panels):
    cases = pairs.audit.stages(path, hits)
    valid = starts(cases)
    data = read(path)["data"]
    extra, readings = 0, 0
    for label, provider in (("first", g.t.task), ("second", g)):
        for q, r in zip(provider.panel(), data[label]["rows"], strict=True):
            if q["uid"] != r["uid"]:
                raise ValueError("Changed panel")
            if q["need"] == "read":
                readings += 1
                extra += int(r["actions"][0][0] in ("facts", "web"))
    counts = Counter(cases.values())
    arms = [len(valid), *(counts[k] for k in FIRST_FAILURE)]
    if readings != 48 or sum(arms) != 192 or not hits["search"] <= valid:
        raise ValueError("Incomplete histories")
    stats = [*arms, len(pairs.paired(panels["search"], valid)), extra]
    return valid, stats


def changes(before, after):
    return len(after - before), len(before - after), len(after) - len(before)


def cross(first):
    rows = []
    for k in b.m.ARMS:
        for label, left, right in (
            ("Local", b.BASE, k + "-late"),
            ("Edited", k + "-early", k),
        ):
            if left in first and right in first:
                prior, current = first[left], first[right]
                rows.append(
                    row(k, label, len(prior), len(current), *changes(prior, current))
                )
    if not rows:
        return []
    return [
        "The late edit replaces layers 24 and 25 with the indicated ranking. Earlier layers either match Local or already have that ranking. Gains and losses count changes in correct first calls on the same questions. The prediction requires a decrease in both contexts for each ranking.",
        "",
        "| Ranking | Earlier layers | Before | After | Gained | Lost | Net |",
        "|---|---|" + "---:|" * 5,
        *rows,
        "",
    ]


def report(teachers):
    if not t.marker(t.RESET, u.MODE).exists():
        return []
    cat = read(g.h.x.h.SNAPSHOT)
    panels = {k: pairs.keys(k, cat) for k in pairs.TESTS}

    def metrics(hits):
        return {
            **hits,
            "search pairs": pairs.paired(panels["search"], hits["search"]),
            "reading pairs": pairs.paired(panels["reading"], hits["reading"]),
        }

    gold = [metrics(x) for x in teachers()]
    files = {
        k: (t.marker(k, u.MODE), t.checked(k, u.MODE)) for k in (b.BASE, *b.m.ARMS)
    }
    files.update(
        {k: (u.marker(k), u.checked(k)) for k in u.ORDER if u.marker(k).exists()}
    )
    before = metrics(files[b.BASE][1])
    first = {}
    calls, comparisons, totals = [], [], []
    for key, (path, hits) in files.items():
        first[key], stats = openings(path, hits, panels)
        result = metrics(hits)
        calls.append(row(key, *stats))
        data = read(path)["data"]
        totals.append(
            row(
                key,
                *(
                    len(result[k])
                    for k in ("search", "search pairs", "reading", "reading pairs")
                ),
                f"{sum(data['buffers'].values()):,.2f}",
                f"{sum(data[p]['seconds'] for p in ('first', 'second')):.2f}",
            )
        )
        for budget, ref in zip((24, 768), gold, strict=True):
            for task, successes in ref.items():
                now = result[task]
                gained, lost, _ = changes(before[task] & successes, now & successes)
                comparisons.append(
                    row(
                        key,
                        task,
                        budget,
                        len(successes),
                        len(now & successes),
                        len(successes - now),
                        len(now - successes),
                        gained,
                        lost,
                    )
                )
    return [
        "### Did the last two layers change whether the student requested evidence?",
        "",
        "The [first action test](ACTIVATIONS.md#did-the-late-edits-make-the-student-skip-a-required-lookup) uses the same files as the internal comparison. Early applies the ranking through layer 23 only. Late uses it in layers 24 and 25 only. A bare ranking name means all layers. Restore is a fresh replay of Local. A correct start needs the required tool and key in the right order. Wrong tool, wrong key, premature answer and invalid or truncated action partition the remaining searches. Paired starts require both opposing questions. Extra calls count readings where the model requested a source despite already having all the evidence.",
        "",
        "| File | Correct /192 | Wrong tool | Wrong key | Answer | Invalid or cut | Paired starts /96 | Extra calls /48 |",
        "|---|" + "---:|" * 7,
        *calls,
        "",
        *cross(first),
        "All students have 24 tokens per action. Seconds count generation over the full panel. Early termination reduces the work performed.",
        "",
        "| File | Search /192 | Both /96 | Reading /48 | Both /24 | Buffers MiB | Seconds |",
        "|---|" + "---:|" * 6,
        *totals,
        "",
        "### Which complete tool decisions survived the crossed edits?",
        "",
        "The 120B teacher used either 24 tokens per action or deliberation with up to 768. Kept and Missed partition teacher wins. Extra counts other successes. Gained and Lost compare teacher wins to those retained by Local on exactly the same items.",
        "",
        "| File | Test | Teacher budget | Teacher | Kept | Missed | Extra | Gained | Lost |",
        "|---|---|" + "---:|" * 7,
        *comparisons,
        "",
    ]
