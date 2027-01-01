"""Match the 120B direct reference to the disjoint repeat problems."""

from functools import cache
from pathlib import Path

import dense_three_direct_reference as direct
import dense_three_offset_trial as trial
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
DEST = trial.ROOT / "repeat-teacher.json"


@cache
def reference():
    z = isolated(direct)
    z.DEST = DEST

    @cache
    def exam():
        trial.data.checked()
        return [
            {"system": z.panel.s.SYSTEM, "user": q.prompt}
            for q in trial.data.questions(trial.NEW)
        ]

    z.exam = exam
    config = z.config
    z.config = lambda: {
        **config(),
        "extension": checksum(SCRIPT),
        "replication": read(trial.data.READY)["digest"],
    }
    return z.reference()


def job():
    from campaign import Work

    return Work(
        "reason-offset-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (trial.data.READY, trial.marker(trial.NEW, trial.fit.RESET), direct.DEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        reference().run()
