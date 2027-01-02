"""Collect matched teacher evidence responses and measurement-free intent probes."""

from functools import cache
from pathlib import Path

import dense_three_contrast_panel as panel
import dense_three_order_teacher as old
import teach_large
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
SOFT = panel.ROOT / "training.json"
REF = panel.ROOT / "direct.json"
STORE = panel.STORE
BATCH = old.BATCH


def intent(q, change):
    if change not in ("decreasing", "increasing"):
        raise ValueError("Unknown direction")
    return {
        "system": "Classify the condition in the quoted question. Do not answer the question. Reply YES or NO only.",
        "user": q["user"].splitlines()[0]
        + "\nWould "
        + change
        + " the observed measurement make the stated condition easier to satisfy? Hold the cutoff fixed.",
    }


@cache
def queries(training):
    if not training:
        return panel.exam()
    raw = panel.examples()
    return raw + [
        intent(q, change) for q in raw[::2] for change in ("decreasing", "increasing")
    ]


def config(training):
    return {
        "script": checksum(SCRIPT),
        "panel": read(panel.READY)["digest"],
        "driver": checksum(old.SCRIPT),
        "protocol": old.data.source.reference.config(),
        "batches": BATCH,
        "training": training,
        "keys": digest([(q["system"], q["user"]) for q in queries(training)]),
    }


def destination(training):
    return SOFT if training else REF


def checked(training, file=None, partial=False):
    items = STORE.load(file or destination(training), config(training))
    qs = queries(training)
    if old.validate(qs, items, training) != len(qs) and not partial:
        raise ValueError("Missing contrast batches")
    return items


def run():
    model = None
    for training in (True, False):
        target = destination(training)
        if target.exists():
            checked(training)
            continue
        part = target.with_suffix(".progress")
        cfg = config(training)
        items = checked(training, part, True) if part.exists() else []
        qs = queries(training)
        if len(items) < len(qs) and model is None:
            model = teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
            if model.thinking:
                raise ValueError("Expected direct teacher")
        for i in range(len(items), len(qs), BATCH):
            batch = qs[i : i + BATCH]
            prompts = [(q["system"], q["user"]) for q in batch]
            answers = (
                old.probabilities(model, batch)
                if training
                else model.generate(prompts, 24)
            )
            items.extend(
                [
                    [digest(q), *answer]
                    for q, answer in zip(prompts, answers, strict=True)
                ]
            )
            STORE.save(
                part, cfg, items, lambda path, t=training: checked(t, path, True)
            )
            print(
                "Verified contrast batches", training, len(items), len(qs), flush=True
            )
        checked(training, part)
        part.replace(target)


def job():
    from campaign import Work

    return Work(
        "condition-rule-teacher",
        REF,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (panel.READY, panel.previous.REF),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
