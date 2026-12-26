"""Compare the same questions across the three unmodified dense models."""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from download import MODELS
from tasks import make_tasks

EQUATION = re.compile(
    r"(\d{4})\s*-\s*(\d{4})\s*=\s*(\d{1,3})(?:\s+years(?: old)?\.?)?(?:\s+\3)?"
)


def answer_with_equation(row, target):
    if row["truncated"]:
        return False
    match = EQUATION.fullmatch(row["answer"].strip())
    return row["correct"] or (match is not None and match[3] == target)


def metrics(directory, role, gold=None):
    by_task = defaultdict(dict)
    for suffix, expected in (("", 550), ("-staged", 100)):
        path = directory / f"{role}-direct-48{suffix}-kernels-grouped-16.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != expected:
            raise ValueError(f"{path} has {len(rows)} of {expected} results")
        for row in rows:
            if (
                row["role"] != role
                or row["revision"] != MODELS[role][1]
                or not row["kernels"]
                or row["mode"] != "direct"
                or row["budget"] != 48
            ):
                raise ValueError(f"Inconsistent model or protocol in {path}")
            cases = by_task[row["domain"], row["uid"]]
            key = row["condition"]
            if key in cases:
                raise ValueError(f"Duplicate {key} for {row['uid']}")
            cases[key] = row
    scores = defaultdict(dict)
    for (domain, uid), cases in sorted(by_task.items()):
        if domain == "control":
            scores["Date arithmetic"][uid] = cases["closed"]["correct"]
            continue
        proposed = cases["staged"]
        supported = proposed["support_count"] == 2
        subset = {
            "closed": cases["closed"]["correct"],
            "supplied": cases["supplied"]["correct"],
            "optional query issued": bool(cases["search"]["queries"]),
            "both supports found in staged": supported,
            "staged exact": proposed["correct"],
            "staged exact with both supports": proposed["correct"] and supported,
            "staged truncated": proposed["truncated"],
        }
        if domain == "fiction":
            subset["supplied and changed both exact"] = (
                cases["supplied"]["correct"] and cases["changed"]["correct"]
            )
            subset["abstained on missing record"] = cases["missing"]["correct"]
            if gold is not None:
                supplied, changed = (
                    answer_with_equation(cases[condition], target)
                    for condition, target in zip(
                        ("supplied", "changed"), gold[uid], strict=True
                    )
                )
                subset["supplied accepting equation"] = supplied
                subset["changed accepting equation"] = changed
                subset["both accepting equations"] = supplied and changed
        for label, value in subset.items():
            scores[domain + " · " + label][uid] = value
    if len(scores) != (17 if gold is None else 20) or any(
        len(r) != 50 for r in scores.values()
    ):
        raise ValueError("Unexpected task distribution")
    return scores


def gain(before, after, repeats=5000):
    if not before or before.keys() != after.keys():
        raise ValueError("Questions must match")
    diff = [int(after[uid]) - int(before[uid]) for uid in sorted(before)]
    n = len(diff)
    rng = random.Random(623)
    draws = sorted(100 * sum(rng.choices(diff, k=n)) / n for _ in range(repeats))
    return (
        diff.count(1),
        diff.count(-1),
        100 * sum(diff) / n,
        draws[int(0.025 * repeats)],
        draws[int(0.975 * repeats)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(".local/results"))
    parser.add_argument("--reference", choices=("3B", "8B"), default="8B")
    parser.add_argument(
        "--equations",
        action="store_true",
        help="Also report the exploratory equation-format sensitivity check.",
    )
    args = parser.parse_args()
    gold = None
    if args.equations:
        gold = {
            t.uid: (t.answers[0], t.changed_answer)
            for t in make_tasks()[0]
            if t.domain == "fiction"
        }
    small, medium, large = [
        metrics(args.dir, role, gold) for role in ("student", "middle", "dense")
    ]
    print("# Dense baselines with the same short-answer protocol\n")
    print(
        f"Counts are out of 50. The final columns compare the 14B and {args.reference} models on identical questions. Changes are percentage points with exploratory paired percentile intervals from 5,000 resamples. A constant difference yields a zero-width empirical interval. These intervals have no correction for multiple comparisons. More truncation means worse performance. Query frequency alone has no preferred direction.\n"
    )
    print(
        f"| Outcome | 3B | 8B | 14B | 14B only | {args.reference} only | Change [95% interval] |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in small:
        a, b, c = small[name], medium[name], large[name]
        if not a.keys() == b.keys() == c.keys():
            raise ValueError("Model questions differ")
        wins, losses, delta, low, high = gain(a if args.reference == "3B" else b, c)
        print(
            f"| {name} | {sum(a.values())} | {sum(b.values())} | {sum(c.values())} | {wins} | {losses} | {delta:+.0f} [{low:+.0f}, {high:+.0f}] |"
        )


if __name__ == "__main__":
    main()
