"""Paired comparisons of held-out runs. One observation per underlying problem."""

import argparse
import json
import random
from pathlib import Path
from statistics import mean


def index(data):
    scores = {}
    for r in data["rows"]:
        group = scores.setdefault(r["kind"], {})
        if r["uid"] in group:
            raise ValueError("Duplicate score")
        group[r["uid"]] = int(r["correct"])
    scores["both"] = {
        k: v * scores["changed"][k] for k, v in scores["supplied"].items()
    }
    if "omitted" in scores:
        scores["complete"] = {
            k: v * scores["missing"][k] * scores["omitted"][k]
            for k, v in scores["both"].items()
        }
    scores["instructions"] = dict(enumerate(map(int, data["instructions"])))
    scores["passage"] = dict(enumerate(data["losses"]))
    for name, parity in [("arithmetic", 0), ("order", 1)]:
        scores[name] = {
            k: v
            for k, v in scores["reason"].items()
            if int(k.split("-")[-1]) % 2 == parity
        }
    return scores


def compare(left, right, draws=5000):
    if (
        left["summary"]["digest"] != right["summary"]["digest"]
        or left["language_digest"] != right["language_digest"]
    ):
        raise ValueError("Unmatched task set or language tokens")
    a, b = index(left), index(right)
    rng = random.Random(9813)
    for name in sorted(a):
        if a[name].keys() != b[name].keys():
            raise ValueError("Unpaired observations")
        diff = [b[name][k] - v for k, v in a[name].items()]
        samples = sorted(
            sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(draws)
        )
        yield (
            name,
            (sum(a[name].values()), sum(b[name].values())),
            (sum(d > 0 for d in diff), sum(d < 0 for d in diff)),
            (mean(diff), samples[draws // 40], samples[-draws // 40 - 1]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    ref = json.loads(args.base.read_text())
    for run in args.runs:
        print("Comparison", args.base.stem, run.stem)
        for k, counts, changes, stats in compare(ref, json.loads(run.read_text())):
            print(k, counts, changes, " ".join(f"{x:.4f}" for x in stats))
