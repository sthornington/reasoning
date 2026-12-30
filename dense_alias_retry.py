"""Secondary time-limit diagnostic on every teacher reply without a stop signal."""

import math
from pathlib import Path
from time import monotonic

import dense_alias_direct as direct
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

DONE = direct.s.ROOT / "teacher-extension.json"
BUDGET = 2048
BATCH = 24


def pending(rows):
    chosen = []
    for i, (key, answer, n, done, state, _) in enumerate(rows):
        if not done:
            if answer or n != 768 or state != "native":
                raise ValueError("Expected exhausted direct reply")
            chosen.append((i, key))
    return chosen


def inputs():
    teacher = direct.TEACHER
    original = direct.checked(teacher)
    panel = direct.s.checked()
    queries = [(key, panel[i][1], panel[i][2], i % 2) for i, key in pending(original)]
    meta = {
        "version": 1,
        "teacher": direct.config(teacher)["model"],
        "source": read(direct.marker(teacher))["digest"],
        "prompts": digest(queries),
        "budget": BUDGET,
        "batch": BATCH,
        "context": 3072,
        "system": direct.s.g.DIRECT,
    }
    return meta, queries


def verify(data, meta, queries, *, partial=False):
    rows = data["rows"]
    if (
        data["meta"] != meta
        or data["digest"] != digest(rows)
        or len(rows) > len(queries)
        or (len(rows) < len(queries) and (not partial or len(rows) % BATCH))
    ):
        raise ValueError("Invalid extended panel")
    for (key, _, _, _), (uid, reply, n, done, secs) in zip(
        queries[: len(rows)], rows, strict=True
    ):
        if (
            key != uid
            or type(n) is not int
            or not 0 < n <= BUDGET
            or type(done) is not bool
            or not isinstance(reply, str)
            or (not done and (reply or n != BUDGET))
            or not 0 < secs < math.inf
        ):
            raise ValueError("Invalid extended reply")
    return rows


def run():
    meta, queries = inputs()
    if DONE.exists():
        verify(read(DONE), meta, queries)
        return
    temp = DONE.with_suffix(".partial")
    rows = verify(read(temp), meta, queries, partial=True) if temp.exists() else []
    if len(rows) < len(queries):
        from teach_large import LargeTeacher

        engine = LargeTeacher(context=meta["context"], memory_fraction=0.695)
        engine.thinking = True
        for start in range(len(rows), len(queries), BATCH):
            group = queries[start : start + BATCH]
            before = monotonic()
            results = engine.generate(
                [(meta["system"], prompt) for _, prompt, _, _ in group], BUDGET
            )
            elapsed = monotonic() - before
            for (uid, _, _, _), (text, n, done) in zip(group, results, strict=True):
                rows.append(
                    [uid, text.strip() if done else "", n, done, elapsed / len(group)]
                )
            data = {"meta": meta, "rows": rows, "digest": digest(rows)}
            verify(data, meta, queries, partial=True)
            tmp = DONE.with_suffix(".pending")
            write(tmp, data)
            tmp.replace(temp)
            print("Teacher follow-up", len(rows), len(queries), flush=True)
    elif not queries:
        write(temp, {"meta": meta, "rows": [], "digest": digest([])})
    cfg, items = inputs()
    verify(read(temp), cfg, items)
    temp.replace(DONE)


def report():
    if not DONE.exists():
        return []
    meta, items = inputs()
    rows = verify(read(DONE), meta, items)
    lines = [
        "### Did the teacher need more time on unfinished puzzles?",
        "",
        "The [additional run](ACTIVATIONS.md#can-additional-time-resolve-the-teachers-unfinished-replies) starts every unfinished prompt again with a 2,048-token allowance. The comparison above keeps the original 768-token scores. A fresh run can change its output even within the first 768 tokens. We count those early successes separately. This selected subset cannot estimate accuracy on all questions.",
        "",
        "| Form | Retried | Right by 768 | Right later | Finished wrong | Unfinished |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for j, name in enumerate(("Letters", "Names")):
        points = [
            (gold == pred, n, done)
            for (_, _, gold, index), (_, pred, n, done, _) in zip(
                items, rows, strict=True
            )
            if index == j
        ]
        lines.append(
            row(
                name,
                len(points),
                sum(ok and n <= 768 for ok, n, _ in points),
                sum(ok and n > 768 for ok, n, _ in points),
                sum(done and not ok for ok, _, done in points),
                sum(not done for _, _, done in points),
            )
        )
    return lines + [""]


def job():
    from campaign import Work

    return Work(
        "alias-deadline",
        DONE,
        ("./vllm-run", "memory_watch.py", Path(__file__).name),
        (direct.marker(direct.TEACHER), direct.s.SEAL),
    )


if __name__ == "__main__":
    run()
