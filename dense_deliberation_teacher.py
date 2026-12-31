"""One teacher load for the information-game extension and matched transfer sets."""

import math
import time
from pathlib import Path

import dense_deliberation_cases as cold
import dense_month_trial as month
import dense_probe_limit as pilot
from binding_portable import checksum
from skills_probe import digest

c = month.c
ROOT = month.u.ROOT / "deliberation" / "teacher"
DONE = ROOT / "finished.json"
SETS = ("cold", "month")
LIMITS = (24, 768)
BATCH = 24


def questions(key):
    return list(cold.cases()) if key == "cold" else month.questions()


def cfg(key, limit):
    if key not in SETS or limit not in LIMITS:
        raise ValueError("Unknown teacher condition")
    return {
        **pilot.p.config(pilot.p.TEACHER),
        "context": 3072,
        "budget": limit,
        "panel": key,
        "tasks": digest(questions(key)),
        "scripts": [checksum(Path(m.__file__)) for m in (cold, month, cold.b)],
        "driver": checksum(Path(__file__)),
        "extension": pilot.cfg()["extension"],
    }


def marker(key, limit):
    return ROOT / f"{key}-{limit}.json"


def month_score(qs, rows, cap):
    hits, cited, pairs, groups = set(), set(), set(), set()
    for q, reply in zip(qs, rows, strict=True):
        _, valid, correct = cold.b.score(q, reply, cap)
        if valid:
            cited.add(q["key"])
        if correct:
            hits.add(q["key"])
    if len(qs) != 384 or len({q["key"] for q in qs}) != 384:
        raise ValueError("Changed panel")
    for i, f, r, w, a, h in hits:
        if not w and (i, f, r, 1, a, h) in hits:
            pairs.add((i, f, r, a, h))
    for i, f, _, _, h in pairs:
        if all((i, f, r, a, h) in pairs for r in (0, 1) for a in (0, 1)):
            groups.add((i, f, h))
    return hits, cited, pairs, groups


def validate(rows, limit):
    for text, n, done in rows:
        if (
            type(done) is not bool
            or type(n) is not int
            or not 0 < n <= limit
            or not isinstance(text, str)
            or (not done and (text or n != limit))
        ):
            raise ValueError("Incomplete generation record")


def checked(key, cap, file=None):
    data = c.load(file or marker(key, cap), cfg(key, cap))
    rows = data["rows"]
    validate(rows, cap)
    if not 0 < data["seconds"] < math.inf or data["tokens"] != sum(v[1] for v in rows):
        raise ValueError("Wrong costs")
    if key == "cold":
        result = cold.assess(rows, cap)
    else:
        result = month_score(questions(key), rows, cap)
    return data, result


def measure(engine, key, cap):
    dst = marker(key, cap)
    if dst.is_file():
        return checked(key, cap)
    spec = cfg(key, cap)
    prompts = [(q["system"], q["user"]) for q in questions(key)]
    part = dst.with_suffix(".progress")
    data = c.load(part, spec) if part.exists() else {"rows": [], "seconds": 0.0}
    seen = len(data["rows"])
    if seen > len(prompts) or seen % BATCH or len(prompts) % BATCH:
        raise ValueError("Mismatched checkpoint")
    validate(data["rows"], cap)
    engine.thinking = cap > 24
    for j in range(seen, len(prompts), BATCH):
        start = time.monotonic()
        outputs = engine.generate(prompts[j : j + BATCH], cap)
        data["seconds"] += time.monotonic() - start
        if len(outputs) != BATCH:
            raise ValueError("Missing answer")
        data["rows"].extend(
            [text.strip() if done else "", n, done] for text, n, done in outputs
        )
        validate(data["rows"], cap)
        c.save(part, spec, data, lambda path: c.load(path, spec))
        print("Verified", key, cap, j + BATCH, flush=True)
    data["tokens"] = sum(v[1] for v in data["rows"])
    c.save(dst, spec, data, lambda path: checked(key, cap, path))
    part.unlink(missing_ok=True)


def run():
    from teach_large import LargeTeacher

    ROOT.mkdir(parents=True, exist_ok=True)
    engine = LargeTeacher(context=3072, memory_fraction=0.695)
    pilot.run(engine)
    scores = {}
    for cap in LIMITS:
        for key in SETS:
            measure(engine, key, cap)
            scores[f"{key}-{cap}"] = list(map(len, checked(key, cap)[1]))
    pilot.checked()
    config = cfg("month", 768)
    c.save(DONE, config, scores, lambda path: c.load(path, config))
    print("Verified teacher games and judgments", scores, flush=True)


def job():
    from campaign import Work

    return Work(
        "verdict-120b",
        DONE,
        ("./vllm-run", "memory_watch.py", "dense_deliberation_teacher.py"),
        (pilot.p.marker(pilot.p.TEACHER), month.m.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
