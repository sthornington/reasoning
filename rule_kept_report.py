"""Aggregate losses at the turn where a successful tool trajectory first fails."""

from collections import Counter

import rule_anchor_errors as errors
import rule_anchor_trial as t
from followups import row
from width_study import read

k = t.keep


def partitions(questions, docs):
    needs = None
    all_scores = {}
    for key, doc in docs.items():
        types, status = errors.status(doc, questions)
        if needs is not None and types != needs:
            raise ValueError("Unmatched trajectories")
        needs = types
        all_scores[key] = {
            i for i, label in status.items() if label == "solved" and needs[i] != "read"
        }
    base = all_scores[k.SHIELD]
    first = all_scores[k.PARENT]
    return all_scores, base & first, first - base, base - first


def changed_actions(questions, before, after):
    out = Counter()
    for label, (qs, book, cat) in zip(("first", "second"), questions, strict=True):
        for q, old, new in zip(
            qs, before[label]["rows"], after[label]["rows"], strict=True
        ):
            if q["uid"] != old["uid"] or old["uid"] != new["uid"]:
                raise ValueError("Changed task")
            left, right = old["actions"], new["actions"]
            success = [
                errors.e.score(q, x, cat, 24, book)["minimal"] for x in (left, right)
            ]
            if q["need"] == "read" or success[0] == success[1]:
                continue
            good, bad = (left, right) if success[0] else (right, left)
            i = next(j for j, (a, b) in enumerate(zip(good, bad)) if a[:2] != b[:2])
            reason = (
                "wrong verdict"
                if good[i][0] == bad[i][0] == "answer"
                and good[i][1].split()[0] != bad[i][1].split()[0]
                else "changed argument"
                if good[i][0] == bad[i][0]
                else bad[i][0]
            )
            out[
                (
                    "lost" if success[0] else "gained",
                    errors.NAMES[q["need"]],
                    i + 1,
                    good[i][0],
                    reason,
                )
            ] += 1
    return out


def losses():
    changes = []
    comparison = []
    for panel in t.live.PANELS:
        if not t.marker(k.PARENT, panel).exists():
            continue
        inputs = errors.panels(panel)
        docs = {
            key: read(t.marker(key, panel))["data"]
            for key in (k.SHIELD, k.PARENT, *k.ARMS)
            if t.marker(key, panel).exists()
        }
        values, shared, gained, lost = partitions(inputs, docs)
        turns = changed_actions(inputs, docs[k.SHIELD], docs[k.PARENT])
        if sum(v for key, v in turns.items() if key[0] == "lost") != len(lost) or sum(
            v for key, v in turns.items() if key[0] == "gained"
        ) != len(gained):
            raise ValueError("Changed actions do not account for paired losses")
        changes.extend(row(panel, *key, count) for key, count in sorted(turns.items()))
        for name in docs:
            successful = values[name]
            comparison.append(
                row(
                    panel,
                    name,
                    len(shared),
                    len(shared & successful),
                    len(gained),
                    len(gained & successful),
                    len(lost),
                    len(lost & successful),
                    len(successful - shared - gained - lost),
                    len(successful),
                )
            )
    if not changes:
        return []
    return [
        "### Where did the four-layer edit first go wrong?",
        "",
        "Each changed search counts once at the first different tool, argument or answer. The comparison follows the successful run on each task. For a loss the success belongs to Shield. For a gain it belongs to the card edit. Direct combines two offline catalogs. Year counts the two wordings separately. Each action has a 24-token budget.",
        "",
        "| Panel | Change | Calls required | Turn | Successful action | Other run | Searches |",
        "|---|---|---|---:|---|---|---:|",
        *changes,
        "",
        "The next table tracks the same searches across files. Shared counts searches solved by both Shield and the card edit. Gains and losses are relative to Shield. New counts successes of a later edit that neither earlier model solved.",
        "",
        "| Panel | File | Shared | Kept | Gains | Retained | Losses | Restored | New | Total |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *comparison,
        "",
    ]


def diagnostics():
    if not k.DONE.exists():
        return []
    data = k.checked()
    sites = []
    for site, *conditions in data["sites"]:
        for name, stats in zip(k.ARMS, conditions, strict=True):
            sites.append(row(site, name, *(f"{v:.6f}" for v in stats)))
    results = []
    for i, kind in enumerate(k.LABELS):
        for name in (k.SHIELD, k.PARENT, "last", *k.ARMS):
            n, changed, start, full, gain, lost, loss = data["tests"][name][i]
            results.append(
                row(kind, name, n, changed, start, full, gain, lost, f"{loss:.4f}")
            )
    checks = []
    for name, info in data["files"].items():
        for j, title in enumerate(("Fit", "Check")):
            n, changed, base, current = map(
                sum, zip(*info["native"][j * 4 : j * 4 + 4], strict=True)
            )
            checks.append(
                row(title, name, n, changed, f"{base / n:.6f}", f"{current / n:.6f}")
            )
    return [
        "### Can we protect later actions in the same adapter?",
        "",
        "The [follow-up intervention](ACTIVATIONS.md#can-we-preserve-later-decisions-while-repairing-the-first-tool-request) uses Shield's activation at the input to each edited weight on each of 312 training prompts. Size is the Frobenius norm of the correction to the first card edit. Leakage measures the fraction of the correction to the input rows in the protected calculation space. Opening measures the relative change to the card edit's output on the intended opening. Remainder is the fraction of its output norm left elsewhere. All measurements use the rounded factors on the same inputs.",
        "",
        "| Layer | File | Size | Leakage | Opening | Remainder |",
        "|---|---|---:|---:|---:|---:|",
        *sites,
        "",
        "On the separate six topics each display has 48 checks. The first six displays begin without a lookup. Card and Web denote the last lookup. Both denotes two calls. Last temporarily substitutes Shield's contribution only at the final prompt token in the four edited layers. The two saved variants change the weights at all positions. Changed counts different leading predictions from Shield. Full requires the entire expected response through stop with correct preceding tokens supplied. Gains and losses compare full responses against Shield. Loss is mean per-response token loss in nats.",
        "",
        "| Display | File | Checks | Changed | Start | Full | Gains | Losses | Loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        "These four calculations per split compare the saved weights against the first card edit. Counts refer to predictions on correct prefixes.",
        "",
        "| Split | File | Positions | Changes | Previous loss | Edited loss |",
        "|---|---|---:|---:|---:|---:|",
        *checks,
        "",
    ]
