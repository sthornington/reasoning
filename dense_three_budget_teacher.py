"""Teacher response pairs from direct and deliberating inference, with no tools."""

import sys
from functools import cache
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import dense_rule_deadline as clock
import dense_three_stock_cases as stock
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
roles = stock.fit.teacher
store = stock.t.j.c
ROOT = stock.fit.ROOT / "deliberation"
SHORT, LONG, EXAM = PANELS = ("direct", "long", "exam")
N = 768


class Request(NamedTuple):
    uid: str
    prompt: str


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Unknown teacher panel")
    return ROOT / (panel + ".json")


def cases(panel):
    marker(panel)
    if panel == EXAM:
        return [q for q in stock.questions() if q.limit == 1]
    return roles.questions()


@cache
def prompts(panel):
    requests = [
        Request(digest((stock.s.SYSTEM, q.prompt)), q.prompt) for q in cases(panel)
    ]
    if (
        len(requests) != N
        or len({q.uid for q in requests}) != N
        or N % clock.BATCH
        or stock.s.SYSTEM != clock.g.live.DIRECT
        or clock.LIMIT != 24
        or clock.TOTAL != 768
    ):
        raise ValueError("Teacher task or allowance changed")
    if panel == EXAM and {q.uid for q in requests} & {q.uid for q in prompts(LONG)}:
        raise ValueError("Training prompt on test panel")
    return requests


@cache
def config(panel):
    if panel == EXAM:
        stock.checked()
        path = stock.READY
    else:
        roles.data.inputs().checked()
        path = roles.data.READY
    spec = {
        "driver": checksum(SCRIPT),
        "teacher": clock.g.live.model_id("teacher"),
        "source": [
            checksum(Path(mod.__file__))
            for mod in (clock, clock.g, clock.teach_large, clock.infer, roles, stock)
        ],
        "panel": panel,
        "parent": read(path)["digest"],
        "inputs": digest(prompts(panel)),
        "thinking": panel != SHORT,
        "limit": clock.LIMIT if panel == SHORT else clock.TOTAL,
        "reserve": clock.LIMIT,
        "batch": clock.BATCH,
        "context": 1536,
    }
    if panel == LONG:
        spec["direct"] = read(marker(SHORT))["digest"]
    return spec


def validate(panel, doc):
    qs = prompts(panel)
    n = len(doc["rows"])
    if n % clock.BATCH:
        raise ValueError("Incomplete teacher batch")
    if panel != SHORT:
        clock.validate(qs, doc)
    else:
        if (
            n > len(qs)
            or len(doc["seconds"]) != n // clock.BATCH
            or any(not 0 < t < 7200 for t in doc["seconds"])
        ):
            raise ValueError("Invalid timing")
        for q, (key, text, size, done, mode) in zip(qs[:n], doc["rows"], strict=True):
            if (
                key != q.uid
                or type(text) is not str
                or type(done) is not bool
                or type(size) is not int
                or not 0 < size <= clock.LIMIT
                or (not done and (text or size != clock.LIMIT))
                or mode != SHORT
            ):
                raise ValueError("Misaligned direct teacher record")
    return n


def checked(panel, file=None):
    doc = store.load(file or marker(panel), config(panel))
    if validate(panel, doc) != N:
        raise ValueError("Incomplete teacher panel")
    return doc


def generate(model, panel, batch):
    if len(batch) != clock.BATCH:
        raise ValueError("Wrong batch size")
    model.thinking = panel != SHORT
    if model.thinking:
        return clock.generate(model, batch)
    pairs = [(stock.s.SYSTEM, q.prompt) for q in batch]
    return [
        [q.uid, text.strip() if done else "", size, done, SHORT]
        for q, (text, size, done) in zip(
            batch, model.generate(pairs, clock.LIMIT), strict=True
        )
    ]


def run(split):
    if split not in (LONG, EXAM):
        raise ValueError("Expected training or examination")
    ROOT.mkdir(parents=True, exist_ok=True)
    model = None
    for panel in (SHORT, LONG) if split == LONG else (EXAM,):
        dst = marker(panel)
        if dst.is_file():
            checked(panel)
            continue
        cfg = config(panel)
        tmp = dst.with_suffix(".progress")
        doc = store.load(tmp, cfg) if tmp.is_file() else {"seconds": [], "rows": []}
        n = validate(panel, doc)
        if n < N and model is None:
            model = clock.teach_large.LargeTeacher(
                context=cfg["context"], memory_fraction=0.695
            )

        def verify(path, cfg=cfg, panel=panel):
            validate(panel, store.load(path, cfg))

        for i in range(n, N, clock.BATCH):
            start = monotonic()
            batch = prompts(panel)[i : i + clock.BATCH]
            rows = generate(model, panel, batch)
            if len(rows) != len(batch):
                raise ValueError("Incomplete teacher output")
            doc["seconds"].append(monotonic() - start)
            doc["rows"].extend(rows)
            store.save(tmp, cfg, doc, verify)
            print("Verified 120B reasoning", panel, len(doc["rows"]), N, flush=True)
        checked(panel, tmp)
        tmp.replace(dst)


def job(split):
    from campaign import Work

    if split not in (LONG, EXAM):
        raise ValueError("Invalid job")
    deps = (roles.READY, stock.READY) if split == LONG else (marker(LONG), stock.DEST)
    return Work(
        "reasoning-budget-" + split,
        marker(split),
        ("./vllm-run", "memory_watch.py", SCRIPT.name, split),
        deps,
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
