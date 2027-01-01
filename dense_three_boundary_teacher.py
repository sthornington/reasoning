"""Independent direct teacher with the same prompt, response limit and sources."""

from functools import cache
from pathlib import Path

import dense_three_boundary_trial as trial
import dense_three_direct_reference as direct
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
cases = trial.cases
DEST = cases.ROOT / "teacher.json"


@cache
def reference():
    z = isolated(direct)
    z.DEST = DEST

    @cache
    def exam():
        cases.checked()
        if cases.N % z.direct.BATCH or z.direct.LIMIT != 24:
            raise ValueError("Mismatched direct teacher")
        return [{"system": cases.s.SYSTEM, "user": q.prompt} for q in cases.questions()]

    z.exam = exam
    configure = z.config
    z.config = lambda: {
        **configure(),
        "extension": checksum(SCRIPT),
        "boundary": read(cases.READY)["digest"],
        "count": cases.N,
    }
    teacher = z.reference()
    teacher.N = cases.N
    return teacher


def job():
    from campaign import Work

    return Work(
        "reason-boundary-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (cases.READY, trial.marker(trial.CROSS, trial.gain.RESET), direct.DEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        reference().run()
