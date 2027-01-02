"""Re-evaluate all sealed comparisons with an independent deliberation allowance."""

from functools import cache
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import NamedTuple

import dense_rule_deadline as clock
import dense_three_contrast_teacher as direct
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
panel = direct.panel
DEST = panel.ROOT / "reasoning.json"
STORE = direct.STORE
CONTEXT = 1536


class Query(NamedTuple):
    index: int
    uid: str
    system: str
    prompt: str


def schedule(qs):
    jobs = [
        Query(i, digest((q["system"], q["user"])), q["system"], q["user"])
        for i, q in enumerate(qs)
    ]
    jobs.sort(key=lambda q: q.system)
    if (
        len(jobs) != panel.N
        or len({q.uid for q in jobs}) != len(jobs)
        or len({q.system for q in jobs}) != 2
        or len(jobs) % clock.BATCH
        or any(
            len({q.system for q in jobs[i : i + clock.BATCH]}) != 1
            for i in range(0, len(jobs), clock.BATCH)
        )
    ):
        raise ValueError("Missing or mixed system batch")
    return jobs


@cache
def prompts():
    return schedule(panel.exam())


@cache
def config():
    qs = prompts()
    baseline = direct.checked(False)
    if (clock.TOTAL, clock.LIMIT, clock.BATCH) != (768, 24, 24) or any(
        baseline[q.index][0] != q.uid for q in qs
    ):
        raise ValueError("Unmatched direct comparison")
    return {
        "source": [
            checksum(SCRIPT),
            checksum(Path(clock.__file__)),
            checksum(direct.SCRIPT),
        ],
        "direct": read(direct.REF)["digest"],
        "driver": direct.config(False),
        "order": digest([(q.index, q.uid) for q in qs]),
        "context": CONTEXT,
        "thinking": True,
        "batch": clock.BATCH,
        "total": clock.TOTAL,
        "reserve": clock.LIMIT,
    }


def validate(qs, doc, complete):
    clock.validate(qs, doc)
    if complete and len(doc["rows"]) != len(qs):
        raise ValueError("Incomplete reference")
    return doc


def verified(file=DEST, complete=True):
    return validate(prompts(), STORE.load(file, config()), complete)


def align(qs, doc):
    validate(qs, doc, True)
    rows = [None] * len(qs)
    for q, record in zip(qs, doc["rows"], strict=True):
        if not 0 <= q.index < len(qs) or rows[q.index] is not None:
            raise ValueError("Repeated assignment")
        rows[q.index] = record
    return rows


def checked():
    doc = verified()
    return align(prompts(), doc), sum(doc["seconds"])


def generate(engine, batch):
    if len(batch) != clock.BATCH or len({q.system for q in batch}) != 1:
        raise ValueError("Unmatched system")
    driver = isolated(clock)
    driver.g = SimpleNamespace(live=SimpleNamespace(DIRECT=batch[0].system))
    return driver.generate(engine, batch)


def run():
    if DEST.exists():
        return checked()
    spec = config()
    qs = prompts()
    part = DEST.with_suffix(".progress")
    doc = verified(part, False) if part.exists() else {"rows": [], "seconds": []}
    n = len(doc["rows"])
    if n < len(qs):
        model = clock.teach_large.LargeTeacher(context=CONTEXT, memory_fraction=0.695)
        model.thinking = True
    for i in range(n, len(qs), clock.BATCH):
        start = monotonic()
        batch = qs[i : i + clock.BATCH]
        added = generate(model, batch)
        if len(added) != len(batch):
            raise ValueError("Missing outputs")
        doc["seconds"].append(monotonic() - start)
        doc["rows"].extend(added)
        STORE.save(part, spec, doc, lambda p: verified(p, False))
        print("Verified 120B reasoning", len(doc["rows"]), len(qs), flush=True)
    verified(part)
    part.replace(DEST)


def job():
    from campaign import Work

    return Work(
        "condition-rule-deliberate",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (direct.REF,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
