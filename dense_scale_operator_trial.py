"""Independently decode the four operator controls and evaluate their external actions."""

import sys
from pathlib import Path

import dense_scale_factor_trial as previous
import dense_scale_minimax_trial as source
import dense_scale_operator_capture as capture
from binding_portable import checksum
from width_study import read

d, w, c, j = capture.fit, capture.w, capture.c, capture.j
SCRIPT = Path(__file__)
RELOAD = "reload"
ORDER = (*d.EDITS, RELOAD)
isolate = j.d.previous.isolate
writer = isolate(w)
writer.ROOT = d.ROOT / "answers"
writer.SCRIPT = SCRIPT
writer.STEPS = tuple((w.WRITE, m) for m in ORDER)
writer.deployment = lambda m: d.deployment(d.ZERO if m == RELOAD else m)
original = writer.config


def config(task, m):
    return {
        **original(task, m),
        "work": checksum(w.SCRIPT),
        "weights": read(d.READY)["digest"],
        "measurement": read(capture.READY)["digest"],
    }


writer.config = config


validate_record = writer.checked


def validate(task, m, file=None):
    result = validate_record(task, m, file)
    if m == RELOAD:
        before = w.checked(w.WRITE, w.ZERO)
        if any(result[key] != before[key] for key in ("inputs", "rows", "work")):
            raise ValueError("Changed work or decisions after reload")
    return result


writer.checked = validate


def checked(m):
    return validate(w.WRITE, m)


controller = isolate(source.prior.prior.base)
controller.d = controller.controller.d = d
controller.SCRIPT = controller.controller.SCRIPT = SCRIPT
TOOLS = source.TOOLS
experiment = controller.experiment


PANELS = (source.FIRST, source.SECOND, TOOLS)


def panel(name=TOOLS):
    return experiment().panel(name)


def jobs():
    from campaign import Work

    deps = [capture.READY, d.READY, w.marker(w.READ, c.RESET)]
    for m in ORDER:
        path = writer.marker(w.WRITE, m)
        yield Work(
            "operator-answer-" + m,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, w.WRITE, m),
            tuple(deps),
        )
        deps.append(path)
    for name in PANELS:
        deps.append(previous.stage(name).marker(c.RESET))
        for item in controller.jobs(name):
            if SCRIPT.name not in item.command or not item.key.startswith("entry-"):
                raise ValueError("Changed comparison")
            yield Work(
                "operator-" + item.key[6:],
                item.marker,
                item.command,
                tuple(dict.fromkeys((*deps, *item.requires))),
            )
        deps.append(panel(name).stage().marker(c.RESET))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        task, m = sys.argv[1:]
        if task == w.WRITE:
            writer.run(task, m)
            checked(m)
        elif task in PANELS:
            stage = panel(task).stage()
            if m in (d.COPY, d.ZERO, c.RESET) and stage.t.deployment(
                m
            ) != previous.stage(task).t.deployment(m):
                raise ValueError("Different tool reference")
            if task == TOOLS:
                stage.t.tools(m)
            else:
                stage.run(m, source.t.DIRECT)
        else:
            raise ValueError("Unexpected test")
