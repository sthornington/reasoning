"""Run a deterministic, paired memory and retrieval experiment locally."""

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from download import MODELS
from infer import Student, Teacher
from tasks import Search, make_tasks, normalize

SYSTEM = (
    "Solve the question. Use supplied records when present and respect fictional facts. "
    "Reply with only the short answer, without explanation or extra words. "
    "If you cannot determine it, reply UNKNOWN."
)
SEARCH = (
    "You can search the local archive by keywords. Results match words, names and titles. "
    "If another record is needed, output only SEARCH followed by a few useful keywords. "
    "Otherwise output only the short answer. If evidence is unavailable, reply UNKNOWN."
)


@dataclass
class Attempt:
    task: object
    condition: str
    docs: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    queries: list = field(default_factory=list)
    tokens: int = 0
    truncated: bool = False

    @property
    def optional_search(self):
        return self.condition in ("search", "search-no-format")

    def prompt(self):
        user = self.task.question
        if self.condition == "search-no-format":
            user = user.removesuffix(" Give the integer only.")
        system = SYSTEM
        form_query = self.condition == "staged" and len(self.queries) < 2
        if form_query:
            system = (
                "You generate keyword queries for an archive. Return only two to six search terms. "
                "Use precise names and terms, without explanations or a final answer."
            )
            user = "Research question: " + user.removesuffix(" Give the integer only.")
        if self.optional_search and len(self.queries) < 2:
            system = SEARCH
            user += f"\nSearch calls remaining: {2 - len(self.queries)}."
        if not form_query and (
            self.condition in ("changed", "missing")
            or (self.task.domain == "fiction" and self.condition != "closed")
        ):
            user += "\nUse only archive records for dates. If a required date is missing, search if possible or return UNKNOWN."
        user += "\nUse one short line, without an explanation."
        if self.queries and (self.condition != "staged" or form_query):
            user += "\nSearches already made: " + " | ".join(self.queries)
        if self.docs:
            user += "\nRecords:\n" + "\n".join(
                f"[{i}] {d}" for i, d in enumerate(self.docs, 1)
            )
        if form_query:
            user += (
                "\nWhich keywords will find the first necessary record?"
                if not self.queries
                else "\nUse a clue from the retrieved records to find the missing information. Next keywords?"
            )
        return system, user

    def step(self, output, search):
        text, length, stopped = output
        self.tokens += length
        self.truncated |= not stopped
        query = re.fullmatch(r"SEARCH\s*:?\s+(.+)", text.strip(), re.IGNORECASE)
        if (
            len(self.queries) < 2
            and stopped
            and (self.condition == "staged" or (self.optional_search and query))
        ):
            keywords = query[1] if query else text.strip()
            self.queries.append(keywords)
            for idx in search.query(keywords):
                if idx not in self.ids:
                    self.ids.append(idx)
                    self.docs.append(search.docs[idx])
            return None

        gold = self.task.answers
        if self.condition == "changed":
            gold = (self.task.changed_answer,)
        elif self.condition == "missing":
            gold = ("UNKNOWN",)
        support = set(self.task.evidence)
        count = len(support.intersection(self.docs))
        correct = (
            bool(normalize(text))
            and not self.truncated
            and normalize(text) in {normalize(a) for a in gold}
        )
        return {
            "uid": self.task.uid,
            "domain": self.task.domain,
            "condition": self.condition,
            "answer": text,
            "correct": correct,
            "abstain": normalize(text) == "unknown",
            "truncated": self.truncated,
            "tokens": self.tokens,
            "queries": self.queries,
            "retrieved_ids": self.ids,
            "support_count": count
            if self.optional_search
            or self.condition in ("bm25", "replay", "staged", "refined")
            else None,
        }


def attempts(tasks, search, replay=None, staged=False, wording=False):
    for task in tasks:
        if wording:
            if task.domain == "fiction":
                yield Attempt(task, "search")
                yield Attempt(task, "search-no-format")
            continue
        if staged:
            if task.evidence:
                yield Attempt(task, "staged")
            continue
        if replay is not None:
            if task.uid in replay:
                ids = replay[task.uid]
                yield Attempt(task, "replay", [search.docs[i] for i in ids], ids)
            continue
        yield Attempt(task, "closed")
        if not task.evidence:
            continue
        yield Attempt(task, "supplied", list(task.evidence))
        ids = search.query(task.question, 4)
        yield Attempt(task, "bm25", [search.docs[i] for i in ids], ids)
        yield Attempt(task, "search")
        if task.domain == "fiction":
            yield Attempt(task, "changed", list(task.changed))
            yield Attempt(task, "missing", list(task.evidence[:1]))


def load(path):
    if path.exists():
        return [json.loads(line) for line in path.read_text().splitlines() if line]
    return []


def group_key(a):
    system, user = a.prompt()
    return a.task.domain, a.condition, len(system) + len(user)


def refined_pairs(tasks, search, rows):
    """Replay final answers with frozen queries and two retrieval policies."""
    from retrieval_probe import replay

    by_uid = {r["uid"]: r for r in rows if r["condition"] == "staged"}
    if not by_uid:
        raise ValueError("Refinement needs staged queries")
    for task in tasks:
        row = by_uid.get(task.uid)
        if row is None or len(row["queries"]) != 2:
            continue
        _, updated = replay(row, task, search)
        for condition, ids in (("replay", row["retrieved_ids"]), ("refined", updated)):
            yield Attempt(task, condition, [search.docs[i] for i in ids], ids)


def run(args, engine=None):
    if args.kernels and args.role == "teacher":
        raise ValueError("--kernels is for the Transformers models only")
    tasks, docs = make_tasks()
    search = Search(docs)
    mode = "think" if args.think else "direct"
    budget = args.budget or (1024 if args.think else 48)
    suffix = "-staged" if args.staged else "-replay" if args.replay else ""
    if args.wording:
        suffix = "-wording"
    if args.refine:
        source = f"{args.role}-{mode}-{budget}-staged"
        if args.kernels:
            source += "-kernels"
        suffix = (
            "-refine"
            if args.refine.stem == source
            else f"-refine-from-{args.refine.stem}"
        )
    if args.kernels:
        suffix += "-kernels"
    if args.grouped:
        suffix += f"-grouped-{args.batch}"
    path = args.out / f"{args.role}-{mode}-{budget}{suffix}.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    replay = None
    if args.replay:
        rows = [r for r in load(args.replay) if r["condition"] == "search"]
        if not rows or any(r["role"] == args.role for r in rows):
            raise ValueError("Replay requires search results from the other model")
        replay = {r["uid"]: r["retrieved_ids"] for r in rows}
    seen = {(r["uid"], r["condition"]) for r in load(path)}
    tasks = tasks[: 3 * args.n]
    cases = (
        refined_pairs(tasks, search, load(args.refine))
        if args.refine
        else attempts(tasks, search, replay, args.staged, args.wording)
    )
    todo = [a for a in cases if (a.task.uid, a.condition) not in seen]
    if args.grouped:
        # Use only information available before generation, never gold answers.
        todo.sort(key=group_key)
    print(f"{len(todo)} remaining -> {path}", flush=True)
    if not todo:
        return engine
    if engine is None:
        engine = (
            Student(args.think, args.kernels, args.role)
            if args.role != "teacher"
            else Teacher(args.think)
        )
    probe = engine.generate(
        [
            ("Answer with only an integer.", "What is 3 times 7?"),
            ("Answer with only a place name.", "Which country is Tokyo in?"),
        ],
        budget if args.think else 32,
    )
    # This checks for a working model/template. A verbose direct response that
    # contains the target is diagnostic. Every truncated scored answer fails.
    checks = [
        {"target_present": target in normalize(text).split(), "tokens": n, "done": done}
        for (text, n, done), target in zip(probe, ("21", "japan"), strict=True)
    ]
    print("Smoke checks", checks, flush=True)
    if not all(r["target_present"] and (r["done"] or not args.think) for r in checks):
        raise RuntimeError("Check model loading and prompt template before evaluating")
    if not all(r["done"] for r in checks):
        print(
            "Warning: short smoke response truncated. Scoring will count unfinished answers as failures.",
            flush=True,
        )
    start = time.monotonic()
    complete = 0
    # Search follow-ups always join the back of the queue.
    with path.open("a") as stream:
        while todo:
            batch, todo = todo[: args.batch], todo[args.batch :]
            outputs = engine.generate([a.prompt() for a in batch], budget)
            for attempt, output in zip(batch, outputs, strict=True):
                row = attempt.step(output, search)
                if row is None:
                    todo.append(attempt)
                    continue
                row.update(
                    role=args.role,
                    kernels=args.kernels,
                    revision=MODELS[args.role][1],
                    mode=mode,
                    budget=budget,
                )
                print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                complete += 1
            print(
                f"{complete} completed, {len(todo)} left in {time.monotonic() - start:.1f}s",
                flush=True,
            )
    return engine


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=MODELS)
    p.add_argument("--n", type=int, default=50, choices=range(1, 51))
    p.add_argument("--think", action="store_true")
    p.add_argument(
        "--kernels", action="store_true", help="Use cached Hub kernels for the student"
    )
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--grouped",
        action="store_true",
        help="Group initial prompts by domain, condition and length",
    )
    p.add_argument("--budget", type=int)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--replay", type=Path)
    group.add_argument(
        "--refine",
        type=Path,
        help="Pair raw and refined retrieval using frozen staged queries",
    )
    group.add_argument("--staged", action="store_true")
    group.add_argument(
        "--wording",
        action="store_true",
        help="Pair optional search with and without the integer-only instruction",
    )
    group.add_argument(
        "--with-staged",
        action="store_true",
        help="Also run the staged pass without reloading the model",
    )
    p.add_argument("--out", type=Path, default=Path(".local/results"))
    args = p.parse_args()
    engine = run(args)
    if args.with_staged:
        args.staged = True
        run(args, engine)
