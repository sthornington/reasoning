"""Matched supervision, distinct operands across splits, and fixed generation conditions."""

import argparse
import json
import re
from pathlib import Path

from skills_probe import evaluate, generate_cases, load_engine

DATA = Path(".local/results/coach")
ACTIVE = ("rate", "anniversary", "rank", "difference")


def signature(case):
    nums = tuple(map(int, re.findall(r"[0-9]+", case.prompt)))
    if case.domain == "rank":
        from skills_probe import COLORS

        names = tuple(sorted(set(case.prompt.split()) & set(COLORS)))
        return (case.domain, names, case.answer)
    if case.domain == "rate":
        # Both orders of multiplication are the same operation.
        return (case.domain, *sorted(nums[:2]), nums[2])
    if case.domain == "difference":
        return (case.domain, *sorted(nums))
    return (case.domain, *nums)


def sets():
    dev = generate_cases("dev", 48)
    used = {signature(r) for r in dev}
    groups = {"dev": dev}
    for split, n in [("fit", 384), ("test", 192)]:
        by_kind = {k: [] for k in ACTIVE}
        for row in generate_cases(split, n * 3, ACTIVE):
            group = by_kind[row.domain]
            key = signature(row)
            if len(group) < n and key not in used:
                group.append(row)
                used.add(key)
        assert all(len(g) == n for g in by_kind.values())
        groups[split] = [row for g in by_kind.values() for row in g]
    return groups


def collect(engine, label, parts=("dev", "fit", "test")):
    data = sets()
    for split in parts:
        out = DATA / label / (split + ".json")
        if out.exists():
            from skills_probe import digest

            assert json.loads(out.read_text())["digest"] == digest(data[split])
            continue
        print("Set", label, split, flush=True)
        evaluate(engine, data[split], out)


if __name__ == "__main__":
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--parts", nargs="+", default=["dev", "fit", "test"])
    args = p.parse_args()
    collect(load_engine(args.model), args.model, args.parts)
