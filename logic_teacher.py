"""Collect independent 120B decisions for distillation and a sealed comparison."""

import logic_groups as g
from infer import path_for
from inquiry import write
from skills_probe import digest
from width_study import read

BUDGET = 768
BATCH = 24
SPLITS = ("fit", "test")
OUT = g.BASE / "teacher"
DONE = OUT / "complete.json"


def spec(split):
    if split not in SPLITS:
        raise ValueError("Invalid teacher panel")
    return {
        "teacher": path_for("teacher").name,
        "limit": BUDGET,
        "batch": BATCH,
        "prompts": g.identity(split),
        "split": split,
        "version": 1,
    }


def checked(split, record, *, partial=False):
    panel = g.panel(split)
    rows = record["rows"]
    if (
        record["spec"] != spec(split)
        or record["digest"] != digest(rows)
        or len(rows) > len(panel)
        or len(rows) % BATCH
        or (not partial and len(rows) != len(panel))
    ):
        raise ValueError("Unverified teacher answers")
    for q, r in zip(panel[: len(rows)], rows, strict=True):
        if (
            r["uid"] != q.uid
            or type(r["finished"]) is not bool
            or not 0 < n_tokens(r) <= BUDGET
            or (not r["finished"] and (r["answer"] or n_tokens(r) != BUDGET))
            or not isinstance(r["answer"], str)
        ):
            raise ValueError("Invalid decision")
    return rows


def n_tokens(row):
    value = row["tokens"]
    if type(value) is not int:
        raise ValueError("Unexpected teacher length")
    return value


def responses(split):
    return checked(split, read(OUT / (split + ".json")))


def collect(engine, split):
    if not engine.thinking:
        raise ValueError("Teacher needs deliberation")
    meta = spec(split)
    target = OUT / (split + ".json")
    if target.is_file():
        return responses(split)
    temp = target.with_suffix(".partial")
    rows = checked(split, read(temp), partial=True) if temp.exists() else []
    panel = g.panel(split)
    for start in range(len(rows), len(panel), BATCH):
        group = panel[start : start + BATCH]
        ans = engine.generate([(g.DIRECT, q.prompt) for q in group], BUDGET)
        for q, (text, n, done) in zip(group, ans, strict=True):
            rows.append(
                {
                    "uid": q.uid,
                    "answer": text.strip() if done else "",
                    "tokens": n,
                    "finished": done,
                }
            )
        data = {"spec": meta, "rows": rows, "digest": digest(rows)}
        checked(split, data, partial=True)
        write(temp, data)
        print("Teacher", split, len(rows), flush=True)
    checked(split, read(temp))
    temp.replace(target)
    return rows


def metrics(panel, answers):
    if len(panel) != len(answers) or len(panel) % 4 or not panel:
        raise ValueError("Partial decision set")
    good = [q.gold == a for q, a in zip(panel, answers, strict=True)]
    flips = [a and b for a, b in zip(good[0::4], good[1::4], strict=True)]
    stable = [a and b for a, b in zip(good[2::4], good[3::4], strict=True)]
    return {
        "legal": sum(a in q.choices for a, q in zip(answers, panel, strict=True)),
        "right": sum(good),
        "flip": sum(flips),
        "stable": sum(stable),
        "both": [
            i for i, (x, y) in enumerate(zip(flips, stable, strict=True)) if x and y
        ],
    }


def job():
    from campaign import Work

    return Work(
        "logic-teacher",
        DONE,
        ("./vllm-run", "memory_watch.py", "logic_teacher.py"),
        (g.BASE / "sites.json",),
    )


def main():
    from teach_large import LargeTeacher

    engine = LargeTeacher(context=1536, memory_fraction=0.695)
    engine.thinking = True
    result = {}
    for split in SPLITS:
        rows = collect(engine, split)
        result[split] = digest(rows)
        summary = metrics(g.panel(split), [x["answer"] for x in rows])
        print(split, summary["right"], len(summary["both"]), flush=True)
    write(DONE, result)


if __name__ == "__main__":
    main()
