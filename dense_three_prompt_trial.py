"""Generate independently with byte-matched earlier-position and last-position exports."""

import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_prompt_plan as plan
import dense_three_stream_trial as stream
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = plan.stats.scan.ROOT / "evaluation"
REPLAY, CROSS, TOOLS = PANELS = stream.PANELS


def fitted():
    z = isolated(stream.fit)
    z.SCRIPT, z.ROOT, z.READY = SCRIPT, ROOT, ROOT / "manifest.json"
    z.rank = SimpleNamespace(
        READY=plan.READY, BUDGETS=plan.BUDGETS, PAIRED=plan.SPREAD, CONTROL=plan.CONTROL
    )
    z.EDITS = plan.EDITS
    z.ORDER = (z.BASE, *plan.EDITS, z.RESET)
    z.selected = lambda: {a: values[0] for a, values in plan.checked().items()}
    cfg = z.config
    z.config = lambda: {
        **cfg(),
        "export": checksum(stream.fit.SCRIPT),
        "selection_source": checksum(plan.SCRIPT),
    }
    checked = z.checked

    def verify(file=z.READY):
        doc = checked(file)
        for n in plan.BUDGETS:
            refs = [doc["files"][k + str(n)] for k in plan.RULES]
            if len({(d["bytes"], d["parameters"]) for d in refs}) != 1:
                raise ValueError("Different file budgets")
        return doc

    z.checked = verify
    return z


fit = fitted()
trial = isolated(stream)
trial.SCRIPT, trial.ROOT, trial.fit = SCRIPT, ROOT / "tests", fit
configure = trial.config
trial.config = lambda p, a: {**configure(p, a), "launcher": checksum(stream.SCRIPT)}
marker = trial.marker
experiment = trial.experiment
parent = trial.parent


def export_job():
    from campaign import Work

    return Work(
        "prompt-export",
        fit.READY,
        ("flock", ".local/prompt-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (plan.READY, stream.fit.READY),
    )


def jobs(p):
    from campaign import Work

    if p not in PANELS:
        raise ValueError("Unknown test")
    deps = [
        fit.READY,
        parent.marker(p, parent.fit.RESET),
        parent.marker(p, parent.fit.FULL),
        stream.runner.native(stream.runner.LOGIC).BUILD,
        stream.runner.native(TOOLS).BUILD,
    ]
    if p == CROSS:
        deps.append(parent.crossed.cases.DEST)
    else:
        deps.append(marker(CROSS, fit.RESET))
        if p == REPLAY:
            deps.append(parent.base.fresh.DEST)
    for a in fit.ORDER:
        path = marker(p, a)
        yield Work(
            "prompt-" + p + "-" + a,
            path,
            (*parent.base.cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, p, a),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            fit.run()
        else:
            trial.run(*sys.argv[1:])
