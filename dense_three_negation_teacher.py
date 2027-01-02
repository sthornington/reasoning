"""Use the identical private panel for both direct and deliberating teacher runs."""

from functools import cache
from math import isfinite
from pathlib import Path
from time import monotonic

import dense_three_contrast_reason as reasoning
import dense_three_negation_panel as panel
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
SHORT = panel.ROOT / "direct.json"
LONG = panel.ROOT / "thinking.json"
STORE = panel.STORE
clock = reasoning.clock


@cache
def prompts():
    return reasoning.schedule(panel.exam())


@cache
def config(long):
    return {
        "source": checksum(SCRIPT),
        "helper": checksum(reasoning.SCRIPT),
        "clock": checksum(Path(clock.__file__)),
        "panel": read(panel.READY)["digest"],
        "task": digest([(q.index, q.uid) for q in prompts()]),
        "teacher": reasoning.direct.old.data.source.reference.config(),
        "thinking": long,
        "context": reasoning.CONTEXT,
        "cap": clock.TOTAL if long else clock.LIMIT,
        "batch": clock.BATCH,
    }


def validate(qs, doc, long, complete):
    if long:
        return reasoning.validate(qs, doc, complete)
    rows = doc["rows"]
    count = len(rows)
    if (
        count > len(qs)
        or complete
        and count != len(qs)
        or count % clock.BATCH
        or len(doc["seconds"]) != count // clock.BATCH
        or any(not isfinite(t) or t <= 0 for t in doc["seconds"])
    ):
        raise ValueError("Incomplete teacher batch")
    for q, (uid, text, n, done, mode) in zip(qs[:count], rows, strict=True):
        if (
            uid != q.uid
            or type(text) is not str
            or type(n) is not int
            or not 0 < n <= 24
            or type(done) is not bool
            or mode != "direct"
            or not done
            and (text or n != 24)
        ):
            raise ValueError("Invalid direct reply")
    return doc


def verified(long, file=None, complete=True):
    doc = STORE.load(file or (LONG if long else SHORT), config(long))
    return validate(prompts(), doc, long, complete)


def checked(long):
    doc = verified(long)
    records = [None] * len(prompts())
    for q, reply in zip(prompts(), doc["rows"], strict=True):
        records[q.index] = reply
    return records, sum(doc["seconds"])


def generate(model, batch, long):
    model.thinking = long
    if long:
        return reasoning.generate(model, batch)
    requests = [(q.system, q.prompt) for q in batch]
    return [
        [q.uid, text.strip() if done else "", size, done, "direct"]
        for q, (text, size, done) in zip(
            batch, model.generate(requests, clock.LIMIT), strict=True
        )
    ]


def run():
    engine = None
    qs = prompts()
    for long, dst in ((False, SHORT), (True, LONG)):
        if dst.exists():
            checked(long)
            continue
        part = dst.with_suffix(".progress")
        spec = config(long)
        doc = (
            verified(long, part, False)
            if part.exists()
            else {"rows": [], "seconds": []}
        )
        start = len(doc["rows"])
        if engine is None and start < len(qs):
            engine = clock.teach_large.LargeTeacher(
                context=reasoning.CONTEXT, memory_fraction=0.695
            )
        for i in range(start, len(qs), clock.BATCH):
            batch = qs[i : i + clock.BATCH]
            t = monotonic()
            responses = generate(engine, batch, long)
            if len(responses) != len(batch):
                raise ValueError("Incomplete generation")
            doc["seconds"].append(monotonic() - t)
            doc["rows"].extend(responses)
            STORE.save(part, spec, doc, lambda p, k=long: verified(k, p, False))
            print(
                "Verified paired polarity", long, len(doc["rows"]), len(qs), flush=True
            )
        verified(long, part)
        part.replace(dst)


def job():
    from campaign import Work

    return Work(
        "polarity-reference",
        LONG,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (panel.READY, reasoning.DEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
