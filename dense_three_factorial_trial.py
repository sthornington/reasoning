"""Independent 120B, 1.82B and compact decisions on the same four presentations."""

import sys
from functools import cache
from pathlib import Path

import dense_three_factorial_data as data
import dense_three_span_teacher as teacher
import dense_three_topic_trial as previous
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
PANEL = "factorial"
DEST = data.ROOT / "teacher.json"
fit = data.fit
ORDER = (previous.JOINT, *fit.ORDER)
t = fit.t


@cache
def questions():
    return data.questions(data.checked()["names"])


@cache
def stage():
    z = isolated(previous)
    z.SCRIPT, z.WIND, z.fit = SCRIPT, PANEL, fit
    z.ORDERS = {PANEL: ORDER, z.DIRECT: fit.ORDER}
    cfg = z.config
    z.config = lambda arm, panel=PANEL: {
        **cfg(arm, panel),
        "sealed": read(data.READY)["digest"],
        "wrapper": checksum(previous.SCRIPT),
    }

    @cache
    def inputs(panel):
        if panel != PANEL:
            raise ValueError("Wrong presentation")
        return [seq for seq, _ in data.checked()["rows"]]

    z.inputs = inputs
    return z


def marker(arm):
    return stage().marker(arm, PANEL)


@cache
def reference():
    ref = isolated(teacher)
    ref.N, ref.DEST, ref.exam = data.N, DEST, questions
    cfg = ref.config
    ref.config = lambda: {
        **cfg(),
        "wrapper": checksum(SCRIPT),
        "panel": read(data.READY)["digest"],
    }
    fn = ref.checked
    ref.checked = lambda file=DEST: fn(file)
    return ref


def jobs():
    from campaign import Work

    deps = [
        data.READY,
        fit.READY,
        previous.x.BUILD,
        previous.data.READY,
        stage().marker(fit.BASE),
    ]
    for arm in ORDER:
        p = marker(arm)
        yield Work(
            "phase-factorial-" + arm,
            p,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(p)
    yield Work(
        "phase-factorial-reference",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "reference"),
        (data.READY, teacher.DEST, marker(fit.RESET)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        if arm == "reference":
            reference().run()
        elif arm in ORDER:
            stage().run(arm, PANEL)
        else:
            raise ValueError("Unknown presentation test")
