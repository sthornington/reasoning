"""CPU-only bounds for static generation padding on a full student direct pass."""

import argparse
from collections import deque
from itertools import pairwise, takewhile
from pathlib import Path

from pilot import attempts, group_key, load
from tasks import DATA, Search, make_tasks


def call_bounds(row, turn):
    """The result stores total tokens across calls, excluding each EOS."""
    queries = len(row["queries"])
    budget = row["budget"]
    truncated = row["truncated"]
    if truncated and turn == queries:
        return budget, budget
    # A truncated call ends an attempt and always uses its full budget.
    # Every other call used at least one slot (its EOS).
    total = row["tokens"] + queries + int(not truncated) - budget * int(truncated)
    others = queries - int(truncated)
    return max(1, total - others * budget), min(budget, total - others)


def simulate(program, rows, search, batch_size, grouped, tokenizer=None):
    """Replay saved queries, keeping lengths fixed under a counterfactual order."""
    queue = deque(sorted(program, key=group_key) if grouped else program)
    useful = sum(
        r["tokens"] + len(r["queries"]) + int(not r["truncated"]) for r in rows.values()
    )
    lower = upper = calls = actual = padded = 0
    inputs = []
    while queue:
        batch = [queue.popleft() for _ in range(min(batch_size, len(queue)))]
        bounds = []
        lengths = []
        for a in batch:
            row = rows[a.task.uid, a.condition]
            turn = len(a.queries)
            bounds.append(call_bounds(row, turn))
            if tokenizer is not None:
                system, user = a.prompt()
                prompt = (
                    tokenizer.apply_chat_template(
                        [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                    + "[THINK][/THINK]Response:"
                )
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                inputs.append(ids)
                lengths.append(len(ids))
            if turn < len(row["queries"]):
                query = row["queries"][turn]
                if a.step(("SEARCH " + query, 1, True), search) is not None:
                    raise ValueError(f"Could not replay query for {a.task.uid}")
                queue.append(a)
            elif a.ids != row["retrieved_ids"]:
                raise ValueError(f"Archive or query behavior changed for {a.task.uid}")
        calls += len(batch)
        lower += len(batch) * max(lo for lo, hi in bounds)
        upper += len(batch) * max(hi for lo, hi in bounds)
        if lengths:
            actual += sum(lengths)
            padded += max(lengths) * len(lengths)
    prompt_stats = ""
    if inputs:
        # Adjacent sorted sequences share each duplicated prefix once per copy.
        common = [
            sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(a, b)))
            for a, b in pairwise(sorted(inputs))
        ]
        repeats = sum(common)
        prompt_stats = (
            f" prefill={actual}/{padded} ({actual / padded:.1%})"
            f" repeated_prefix_tokens={repeats} ({repeats / actual:.1%})"
            + "".join(
                f" full_pages_{size}={sum(n // size * size for n in common)}"
                for size in (256, 64, 32, 16)
            )
        )
    print(
        f"{'grouped' if grouped else 'original'} b={batch_size} calls={calls} "
        f"useful={useful} scheduled={lower}..{upper} "
        f"occupied={useful / upper:.1%}..{useful / lower:.1%}" + prompt_stats
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--batch", type=int, nargs="+", default=[16])
    parser.add_argument(
        "--tokenizer",
        type=Path,
        help="Optional local checkpoint for measuring prompt padding",
    )
    args = parser.parse_args()
    if not DATA.exists():
        parser.error("Expected the local MuSiQue dataset used by the pilot")
    if any(b < 1 for b in args.batch):
        parser.error("Batch sizes must be positive")
    records = load(args.log)
    rows = {(r["uid"], r["condition"]): r for r in records}
    if len(records) != len(rows) or any(
        r["role"] != "student" or r["mode"] != "direct" for r in records
    ):
        parser.error("Expected a single student direct run with unique conditions")
    tasks, docs = make_tasks()
    search = Search(docs)
    if rows.keys() != {(a.task.uid, a.condition) for a in attempts(tasks, search)}:
        parser.error("Expected the complete primary pass of 550 outcomes")
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer,
            local_files_only=True,
            fix_mistral_regex=True,
            padding_side="left",
        )
    for size in args.batch:
        for grouped in (False, True):
            simulate(attempts(tasks, search), rows, search, size, grouped, tokenizer)


if __name__ == "__main__":
    main()
