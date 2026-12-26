"""Replay staged searches at the original budget. No model or answer generation."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from tasks import Search, make_tasks

WORDS = re.compile(r"[^\W_]+")


def refine(question, query1, query2, first_records) -> str:
    """Keep a single new alphabetic word copied from a first-round passage.

    first_records contains the actual passage strings, including distractors.
    Preserve the model's second query if the clue is absent or ambiguous.
    """
    previous = set(WORDS.findall((question + " " + query1).casefold()))
    novel = set(WORDS.findall(" ".join(first_records).casefold())) - previous
    candidates = [
        word
        for word in WORDS.findall(query2)
        if word.isalpha() and word.casefold() in novel
    ]
    return candidates[0] if len(candidates) == 1 else query2


def replay(row, task, search):
    """Return a revised query list and ordered document IDs for answer replay."""
    queries = list(row["queries"])
    if len(queries) < 2:
        return queries, list(row["retrieved_ids"])
    query1, query2 = queries
    ids = search.query(query1)
    first_records = [search.docs[i] for i in ids]
    original = list(dict.fromkeys(ids + search.query(query2)))
    if original != row["retrieved_ids"]:
        raise ValueError(f"Index or search settings changed for {task.uid}")
    revised = refine(task.question, query1, query2, first_records)
    return [query1, revised], list(dict.fromkeys(ids + search.query(revised)))


def summarize(rows, tasks, search):
    stats = defaultdict(Counter)
    seen = set()
    for row in rows:
        uid = row["uid"]
        if uid in seen or row["condition"] != "staged":
            raise ValueError(f"Expected one staged result per task, got {uid}")
        seen.add(uid)
        task = tasks[uid]
        queries, ids = replay(row, task, search)
        # Only the scorer sees supporting passages and the expected alias.
        expected = {search.ids[d] for d in task.evidence}
        original = expected.issubset(row["retrieved_ids"])
        revised = expected.issubset(ids)
        c = stats[task.domain]
        c["n"] += 1
        c["two_calls"] += len(queries) == 2
        c["changed"] += queries != row["queries"]
        c["original"] += original
        c["revised"] += revised
        c["gained"] += revised and not original
        c["lost"] += original and not revised
        if task.domain == "fiction" and len(queries) == 2:
            catalog = task.evidence[0]
            alias = catalog.split(" by ")[1].split(" was first published")[0]
            copied = alias.casefold() in WORDS.findall(row["queries"][1].casefold())
            c["catalog_first"] += search.ids[catalog] in search.query(queries[0])
            c["alias_copied"] += copied
            c["copied_miss"] += copied and not original
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    paths = parser.parse_args().paths or sorted(
        Path(".local/results").glob("student-direct-48-staged*.jsonl")
    )
    if not paths:
        parser.error("Run the student staged pilot first")
    tasks, docs = make_tasks()
    by_id = {task.uid: task for task in tasks}
    search = Search(docs)
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        print(path.name)
        for domain, counts in sorted(summarize(rows, by_id, search).items()):
            print(domain, json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
