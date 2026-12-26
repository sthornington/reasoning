"""Summarize complete or partial pilot logs, pairing the same cases across conditions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def kernel_comparison(reference, optimized):
    pairs = [
        (before[uid], optimized[key][uid])
        for key, before in reference.items()
        if key in optimized
        for uid in before.keys() & optimized[key].keys()
    ]
    return {
        "pairs": len(pairs),
        "before": sum(a["correct"] for a, b in pairs),
        "after": sum(b["correct"] for a, b in pairs),
        "wins": sum(b["correct"] and not a["correct"] for a, b in pairs),
        "losses": sum(a["correct"] and not b["correct"] for a, b in pairs),
        "answers": sum(a["answer"] != b["answer"] for a, b in pairs),
        "queries": sum(a["queries"] != b["queries"] for a, b in pairs),
    }


def compare(title, before, after):
    counts = kernel_comparison(before, after)
    print(f"\n### {title}\n")
    print(
        "Of {pairs} matched outcomes, exact matches changed from {before} to {after}. "
        "{wins} improved and {losses} regressed. {answers} final strings and "
        "{queries} query sequences changed.".format(**counts)
    )


def paired(runs):
    for name, table in runs.items():
        original, grouped, _ = name.rpartition("-grouped-")
        if grouped and original in runs:
            compare(f"{name} compared with the original order", runs[original], table)
        if name + "-kernels" in runs:
            compare(f"{name} with optional kernels", table, runs[name + "-kernels"])
        if not name.startswith("teacher-"):
            continue
        student = runs.get(name.replace("teacher-", "student-", 1))
        if not student:
            continue
        for domain in ("real", "fiction"):
            method = "staged" if name.endswith("-staged") else "search"
            base = runs.get(
                name.removesuffix("-staged").replace("teacher-", "student-", 1)
            )
            if not base:
                continue
            teacher, independent = table[domain, method], student[domain, method]
            closed, supplied = base[domain, "closed"], base[domain, "supplied"]
            ids = teacher.keys() & independent.keys() & closed.keys() & supplied.keys()
            if not ids:
                continue
            target = [
                i for i in ids if teacher[i]["correct"] and not closed[i]["correct"]
            ]
            print(f"\n### {domain} with {method} on {len(ids)} paired questions\n")
            print(
                f"The teacher solved {len(target)} questions that the closed-book student missed. "
                f"Of those, the student solved {sum(supplied[i]['correct'] for i in target)} "
                f"with supplied evidence and {sum(independent[i]['correct'] for i in target)} "
                "with its own searches."
            )


def report(paths):
    runs = {}
    for path in paths:
        table = defaultdict(dict)
        runs[path.stem] = table
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = (r["domain"], r["condition"])
            if r["uid"] in table[key]:
                raise ValueError(f"Duplicate result {key} {r['uid']}")
            table[key][r["uid"]] = r
        print(f"\n## {path.stem}\n")
        print("| Task | Condition | Exact | Abstain | Truncated | Both supports |")
        print("|---|---|---:|---:|---:|---:|")
        for (domain, condition), cases in sorted(table.items()):
            rows = list(cases.values())
            counts = {
                k: sum(r[k] for r in rows) for k in ("correct", "abstain", "truncated")
            }
            full = (
                sum(r["support_count"] == 2 for r in rows)
                if rows[0]["support_count"] is not None
                else "—"
            )
            total = len(rows)
            print(
                f"| {domain} | {condition} | {counts['correct']}/{total} | {counts['abstain']} | {counts['truncated']} | {full} |"
            )
        print()
        if ("fiction", "search-no-format") in table:
            for variant in ("search", "search-no-format"):
                trials = table["fiction", variant]
                calls = sum(bool(r["queries"]) for r in trials.values())
                print(f"- {variant} used search on {calls}/{len(trials)} questions.")
        for domain in ("real", "fiction"):
            if (domain, "refined") in table:
                old, new = table[domain, "replay"], table[domain, "refined"]
                ids = old.keys() & new.keys()
                wins = sum(new[i]["correct"] and not old[i]["correct"] for i in ids)
                losses = sum(old[i]["correct"] and not new[i]["correct"] for i in ids)
                changed = sum(
                    new[i]["retrieved_ids"] != old[i]["retrieved_ids"] for i in ids
                )
                print(
                    f"- {domain} ({len(ids)} paired) — refinement changed records on {changed} questions. "
                    f"{wins} answers improved and {losses} regressed."
                )
            supplied, search, closed = (
                table[domain, key] for key in ("supplied", "search", "closed")
            )
            common = supplied.keys() & search.keys() & closed.keys()
            if not common:
                continue
            lost = [
                i for i in common if supplied[i]["correct"] and not search[i]["correct"]
            ]
            fixed = [
                i for i in common if search[i]["correct"] and not supplied[i]["correct"]
            ]
            retrieved = [i for i in lost if search[i]["support_count"] == 2]
            both = sum(search[i]["support_count"] == 2 for i in common)
            print(
                f"- {domain} ({len(common)} paired) — {len(lost)} supplied-only wins, {len(fixed)} search-only wins. "
                f"{len(retrieved)} of the supplied-only wins had both records in search. "
                f"{both} retrieved both records, {sum(not search[i]['queries'] for i in common)} issued no queries."
            )
        supplied, changed = table["fiction", "supplied"], table["fiction", "changed"]
        common = supplied.keys() & changed.keys()
        if common:
            passed = sum(
                supplied[i]["correct"] and changed[i]["correct"] for i in common
            )
            print(
                f"- Correct in both the original and changed fictional archive on {passed}/{len(common)} cases."
            )
    paired(runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="*")
    args = p.parse_args()
    report(args.paths or sorted(Path(".local/results").glob("*.jsonl")))
