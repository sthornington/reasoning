"""Offline 120B direct response reference for the same 960 fresh histories."""

from functools import cache
from pathlib import Path
from time import monotonic

import dense_three_span_trial as trial
import infer
import live_reserve
import teach_large
from binding_portable import checksum
from skills_probe import digest
from width_study import read

d, j = trial.d, trial.t.j
SCRIPT = Path(__file__)
DEST = d.ROOT / "reference.json"
N = d.EXAM * 2
BATCH = 24
LIMIT = 24


@cache
def exam():
    doc = d.checked()
    qs = list(d.examples(doc["names"]))[d.N :]
    if len(qs) != N or any(q["index"] < d.TRAIN for q in qs):
        raise ValueError("Development item in evaluation")
    return qs


def config():
    return {
        "driver": checksum(SCRIPT),
        "teacher": live_reserve.model_id("teacher"),
        "input": read(d.READY)["digest"],
        "cases": digest(exam()),
        "weights": read(trial.edit.READY)["digest"],
        "source": [checksum(Path(x.__file__)) for x in (infer, teach_large)],
        "batch": BATCH,
        "limit": LIMIT,
        "context": 1024,
        "thinking": False,
    }


def validate(doc, qs):
    rows = doc["rows"]
    n = len(rows)
    if (
        n > len(qs)
        or n % BATCH
        or len(doc["seconds"]) != n // BATCH
        or any(not 0 < x < 7200 for x in doc["seconds"])
    ):
        raise ValueError("Bad teacher batch")
    for q, (tag, text, size, done) in zip(qs[:n], rows, strict=True):
        if (
            tag != digest((q["system"], q["user"]))
            or type(text) is not str
            or type(done) is not bool
            or type(size) is not int
            or not 0 < size <= LIMIT
            or (not done and size != LIMIT)
        ):
            raise ValueError("Wrong teacher history")
    return n


def checked(file=DEST):
    doc = j.c.load(file, config())
    if validate(doc, exam()) != N:
        raise ValueError("Partial teacher generation")
    return doc


def prompts(qs):
    return [(q["system"], q["user"]) for q in qs]


def run():
    if DEST.exists():
        return checked()
    cfg = config()
    path = DEST.with_suffix(".progress")
    doc = j.c.load(path, cfg) if path.is_file() else {"rows": [], "seconds": []}
    n = validate(doc, exam())
    if n < N:
        model = teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
        if model.thinking:
            raise ValueError("Expected direct responses")
        for i in range(n, N, BATCH):
            batch = prompts(exam()[i : i + BATCH])
            before = monotonic()
            result = model.generate(batch, LIMIT)
            doc["seconds"].append(monotonic() - before)
            doc["rows"].extend(
                [[digest(q), *reply] for q, reply in zip(batch, result, strict=True)]
            )
            j.c.save(path, cfg, doc, lambda f: validate(j.c.load(f, cfg), exam()))
            print("Verified 120B transfer", i + BATCH, N, flush=True)
    checked(path)
    path.replace(DEST)


def job():
    from campaign import Work

    return Work(
        "span-teacher-direct",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (d.READY, trial.edit.READY, trial.stage().marker(trial.edit.RESET)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
