"""Matched 24-token 120B baseline on the sealed reasoning transfer panel."""

from functools import cache
from pathlib import Path

import dense_three_span_teacher as direct
import dense_three_transfer as panel
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
DEST = panel.ROOT / "direct-teacher.json"


@cache
def exam():
    z = panel.stage()
    student = z.study().student()
    qs = z.questions()
    if (
        len(qs) != panel.N
        or panel.N % direct.BATCH
        or student.reserve.LIMIT != direct.LIMIT
        or student.s.SYSTEM != panel.s.SYSTEM
        or len({q.prompt for q in qs}) != len(qs)
    ):
        raise ValueError("Unmatched teacher controls")
    return [{"user": q.prompt, "system": panel.s.SYSTEM} for q in qs]


def config():
    return {
        "script": checksum(SCRIPT),
        "source": [
            checksum(Path(x.__file__))
            for x in (direct, direct.infer, direct.teach_large, panel)
        ],
        "seed": read(panel.SEAL)["digest"],
        "cases": digest(exam()),
        "teacher": direct.live_reserve.model_id("teacher"),
        "limit": direct.LIMIT,
        "batch": direct.BATCH,
        "context": 1024,
        "thinking": False,
    }


@cache
def reference():
    z = isolated(direct)
    z.N, z.DEST, z.exam, z.config = panel.N, DEST, exam, config
    check = z.checked
    z.checked = lambda file=DEST: check(file)
    return z


def job():
    from campaign import Work

    return Work(
        "three-generalize-direct-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (
            panel.SEAL,
            panel.stage().study().student().marker(panel.t.REF, panel.t.DIRECT),
        ),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        reference().run()
