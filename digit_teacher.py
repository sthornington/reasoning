"""Measure teacher successes lost on both unassisted digit panels."""

import digit_review as v
import state_transfer as transfer
from inquiry import write
from skills_probe import Case, digest
from width_study import read

DONE = v.ROOT / "teacher.json"


def cases():
    rows = []
    for n, qs in enumerate((v.d.c.prompts(), v.other.panel())):
        for j, (q, _, answer) in enumerate(qs[v.d.c.f.SPLIT :]):
            rows.append(
                Case(
                    f"digits-{n}-{j}", "add" if j // 100 % 2 else "subtract", q, answer
                )
            )
    if len(rows) != 800 or len({x.prompt for x in rows}) != 800:
        raise ValueError("Missing or repeated teacher questions")
    return rows


def config():
    return {
        **transfer.z.spec("teacher"),
        "version_digits": 1,
        "layouts": None,
        "cases": digest(cases()),
    }


def score(rows, questions):
    hits = [set(), set()]
    if len(questions) != 800:
        raise ValueError("Wrong number of questions")
    for i, (record, q) in enumerate(zip(rows, questions, strict=True)):
        if (
            record["uid"] != q.uid
            or not 0 < record["n"] <= v.live.BUDGET
            or type(record["done"]) is not bool
            or not record["done"]
            and record["pred"]
        ):
            raise ValueError("Invalid response")
        if record["done"] and record["pred"].strip() == q.answer:
            hits[i // 400].add(i % 400)
    return [(ids, {j // 2 for j in ids if not j % 2 and j + 1 in ids}) for ids in hits]


def checked():
    doc = read(DONE)
    data = doc["data"]
    if doc["digest"] != digest(data) or doc["config"] != config():
        raise ValueError("Changed reference run")
    transfer.resources("teacher", data)
    return score(data["rows"], cases())


def run():
    cfg = config()
    qs = cases()
    data = transfer.collect("teacher", cfg, qs, {}, DONE.with_suffix(".log"))
    transfer.resources("teacher", data)
    expected = score(data["rows"], qs)
    if cfg != config():
        raise ValueError("Changed teacher")
    write(DONE, {"config": cfg, "digest": digest(data), "data": data})
    if checked() != expected:
        raise ValueError("Wrong replay")


def job():
    from campaign import Work

    return Work(
        "teacher-review-digits",
        DONE,
        ("./vllm-run", "memory_watch.py", "digit_teacher.py"),
        (v.DONE, v.REPEAT, transfer.marker("teacher")),
    )


if __name__ == "__main__":
    run()
