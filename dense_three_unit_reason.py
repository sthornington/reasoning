"""Run the same 192 questions with the 120B teacher's deliberation budget."""

from functools import cache
from pathlib import Path

import dense_three_contrast_reason as source
import dense_three_operator_context as direct
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
DEST = direct.ROOT / "deliberating.json"
stage = isolated(source)
stage.direct, stage.SCRIPT, stage.DEST = direct, SCRIPT, DEST
previous = stage.config


@cache
def prompts():
    jobs = [
        stage.Query(i, digest((q["system"], q["user"])), q["system"], q["user"])
        for i, q in enumerate(direct.panel(True))
    ]
    if (
        len(jobs) != direct.TEST
        or len({q.uid for q in jobs}) != len(jobs)
        or len({q.system for q in jobs}) != 1
        or len(jobs) % stage.clock.BATCH
    ):
        raise ValueError("Unpaired deliberation")
    return jobs


@cache
def config():
    return {**previous(), "protocol": checksum(source.SCRIPT)}


def checked():
    doc = stage.verified(DEST)
    return stage.align(prompts(), doc), sum(doc["seconds"])


stage.prompts, stage.config, stage.checked = prompts, config, checked


def job():
    from campaign import Work

    return Work(
        "comparison-unit-deliberating",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (direct.REF,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage.run()
