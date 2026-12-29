"""Aggregate measured channel changes and held-out matched decisions."""

from statistics import fmean

import rule_group_files as f
import rule_width_mix_report as mr
from followups import row


def panel(rows):
    tasks = f.mix.group(rows)
    return {**tasks, "Total": [v for group in tasks.values() for v in group]}


def paired(rows):
    """Require both continuations of the same contrast, including later calls."""
    paths = f.mix.group(rows)

    def flags(values):
        return [v[1] for v in values]

    def both(a, b):
        return [x and y for x, y in zip(a, b, strict=True)]

    hits = {
        "product": flags(paths["Products"]),
        "tools": both(flags(paths["Card"]), flags(paths["Web"]))
        + both(flags(paths["Other"]), flags(paths["Mismatch"])),
    }
    for k in f.b.SKILLS[2:]:
        items = flags(paths[k])
        hits[k] = both(items[::2], items[1::2])
    if {k: len(v) for k, v in hits.items()} != f.g.TASKS:
        raise ValueError("Incomplete decision pairs")
    return {(k, i) for k, v in hits.items() for i, ok in enumerate(v) if ok}


def paired_lines(data, study):
    results = {study.PARENT: paired(data["before"])}
    results.update({k: paired(v["tests"]["check"]) for k, v in data["files"].items()})
    wide = paired(data["wide"])
    results[f.mix.WIDE] = wide
    baseline = results[study.PARENT]
    for name, current in results.items():
        yield row(
            name,
            *(sum(k == key for k, _ in current) for key in f.g.TASKS),
            len(current),
            len(current - baseline),
            len(baseline - current),
            len(current & wide),
            len(wide - current),
        )


def mask_lines(data, study):
    from itertools import combinations

    choices = {
        study.PARENT: data["original"],
        **{k: v["mask"] for k, v in data["files"].items()},
    }
    for a, b in combinations(choices, 2):
        layers = common = changed = 0
        expected = 0.0
        for u, v in zip(choices[a], choices[b], strict=True):
            if len(u) != len(v):
                raise ValueError("Unmatched layer widths")
            if not u:
                continue
            layers += int(u != v)
            changed += len(set(u) - set(v))
            common += len(set(u) & set(v)) - 1
            expected += (len(u) - 1) ** 2 / (f.b.cut.COUNT - 1)
        yield row(a, b, layers, changed, common, f"{expected:.2f}")


def summary(data, parent):
    base = panel(data["before"])
    wide = panel(data["wide"])
    output = {
        parent: base,
        **{name: panel(v["tests"]["check"]) for name, v in data["files"].items()},
    }
    for name, tasks in output.items():
        for key, current in tasks.items():
            solved, kept, missed, _ = mr.matched(current, wide[key])
            _, _, lost, gained = mr.matched(current, base[key])
            yield row(name, key, len(current), solved, gained, lost, kept, missed)


def scores(data, parent):
    for name, rec in [
        (parent, data["reference"]),
        *((name, v["check"]) for name, v in data["files"].items()),
    ]:
        for key, (single, pair) in zip(f.g.TASKS, rec["final"], strict=True):
            yield row(name, key, f"{single:.6f}", f"{pair:.6f}")
        a, b = map(fmean, zip(*rec["final"], strict=True))
        yield row(name, "Mean", f"{a:.6f}", f"{b:.6f}")


def changes(data):
    for name, rec in data["files"].items():
        for i, values in rec["check"]["cuts"].items():
            idx = int(i)
            delta = len(set(data["original"][idx]) - set(rec["mask"][idx]))
            before, after = values
            paired = [a[1] - b[1] for a, b in zip(after, before, strict=True)]
            yield row(
                name,
                idx,
                delta,
                *(f"{v:.6f}" for v in map(fmean, zip(*before, strict=True))),
                *(f"{v:.6f}" for v in map(fmean, zip(*after, strict=True))),
                sum(x < 0 for x in paired),
                sum(x > 0 for x in paired),
            )


def report(study):
    if not study.DONE.exists():
        return []
    data = study.records()
    first = data["files"][study.ARMS[0]]
    return [
        f"### Which channel groups can replace the original cuts in {study.PARENT}?",
        "",
        f"Every [group selection](ACTIVATIONS.md#can-the-remaining-channels-correct-an-earlier-cut) kept {first['parameters']:,} parameters and {first['bytes']:,} bytes including {first['adapter']:,} adapter bytes. Each of the four exports reproduced its assembled scores after reload. The full and previously cut layouts reproduced their own scores after rollback.",
        "",
        "Local protects each feed-forward output on the current input. Path targets the wider residual following the block. Paired also protects differences within a decision pair. Rotated mismatches the paired target within each task during selection. Each method used 56 pairs, then froze the removals before measuring a separate 56 pairs. All four evaluations use the true pairings.",
        "",
        "State and Difference are relative squared errors after the final block, before normalization, at the first differing response position. Each task has equal weight in the mean. Smaller values indicate closer agreement with the full student.",
        "",
        "| Method | Task | State | Difference |",
        "|---|---|---:|---:|",
        *scores(data, study.PARENT),
        "",
        "These 120 diagnostic passes use supplied prefixes. Product requires both products. A tool path requires all actions and the verdict. Gains and losses compare with the earlier cut. The last two columns refer to the wider student's successes. Independent generation and 120B teacher comparisons are separate.",
        "",
        "| Method | Task | Cases | Pass | Gains | Losses | Wide kept | Wide missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *summary(data, study.PARENT),
        "",
        "These 56 contrasts require complete responses on both sides. The two tool calls being contrasted must each lead to the right subsequent actions and verdict. Unpaired reading and other guard cases are omitted here. The supplied prefixes are the same as above. Gains and losses compare with the original cut.",
        "",
        "| File | Products /16 | Tools /24 | Logic /4 | Riddle /4 | Arithmetic /4 | Ordering /4 | Total /56 | Gains | Losses | Wide kept | Wide missed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *paired_lines(data, study),
        "",
        "Layer differences and exchanged groups compare actual mask choices. Shared counts groups removed by both methods, excluding the required removal of the partially padded group. The last column gives the expected intersection for independent uniform draws at the same widths. Agreement alone cannot establish that a group is dispensable.",
        "",
        "| First | Second | Different layers | Exchanged groups | Shared removals | Uniform expectation |",
        "|---|---|---:|---:|---:|---:|",
        *mask_lines(data, study),
        "",
        "At each narrowed layer the two masks see exactly the same incoming state, including prior changes. Exchanges counts 256-channel groups newly retained in place of another group. Before and After show mean errors immediately after this layer. Better and Worse count tasks with smaller and larger difference errors. These comparisons cannot establish a causal effect on the final answer.",
        "",
        "| Method | Layer | Exchanges | State before | Difference before | State after | Difference after | Better | Worse |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *changes(data),
        "",
    ]
