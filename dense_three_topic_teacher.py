"""Independent 120B comparison using exactly the reserved wind histories."""

from functools import cache
from pathlib import Path

import dense_three_span_teacher as source
import dense_three_topic_trial as trial
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
data = trial.data
DEST = data.ROOT / "wind-teacher.json"


@cache
def exam():
    doc = data.checked()
    qs = data.questions(data.d.checked(), data.WIND, doc["novel"])
    if len(qs) != data.HELD or any(q["index"] < data.d.TRAIN for q in qs):
        raise ValueError("Unexpected development problem")
    return qs


@cache
def reference():
    ref = isolated(source)
    ref.N, ref.DEST, ref.exam = data.HELD, DEST, exam
    prior = ref.config
    ref.config = lambda: {
        **prior(),
        "source": checksum(SCRIPT),
        "wind": read(data.READY)["digest"],
    }
    check = ref.checked
    ref.checked = lambda file=DEST: check(file)
    return ref


def job():
    from campaign import Work

    return Work(
        "topic-wind-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (data.READY, trial.marker(trial.fit.RESET, trial.WIND)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        reference().run()
