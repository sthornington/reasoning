"""Deploy the modified feed-forward channels in the same independent evaluators."""

import sys
from functools import cache
from pathlib import Path

import dense_battery_cue as cue
import dense_ready_fit as fit
import dense_station_trial as old
from binding_portable import checksum
from width_study import read

t, PLAY, check = old.t, old.PLAY, old.check
stations, reference = old.stations, old.reference
SCRIPT = "dense_ready_trial.py"
PANELS = {
    "depth": stations.cases,
    "exhibits": check,
    "voltage": cue.base,
    "reworded": cue,
}


@cache
def runner():
    study = fit.cap.parent.isolated(old.source)
    study.fit, study.SCRIPT = fit, SCRIPT
    return study


@cache
def stage(k):
    study = runner().stage(k)

    def layout(k, arm, panel):
        study.marker(k, arm, panel)
        cfg, files = study.action.layout(k, check.JOINT, panel)
        edits = fit.checked(k)["edits"]
        if arm != fit.RESET:
            result = edits[arm]
            if any(result[key] != cfg[key] for key in ("parameters", "bytes")):
                raise ValueError("Different size")
            cfg.update(model=result["model"], adapter=result["adapter"])
            files = fit.model(k), fit.path(k, arm)
        if sum(f.stat().st_size for f in files) != cfg["bytes"]:
            raise ValueError("Changed physical deployment")
        cfg.update(
            code=checksum(Path(__file__)),
            evaluator=checksum(Path(study.__file__)),
            weights=read(fit.marker(k))["digest"],
            unaltered=read(study.action.marker(k, check.JOINT, panel))["digest"],
            file=f"ready-{k}-{arm}",
            rule=arm,
        )
        return cfg, files

    study.layout = layout
    study.stages()[0].layout = layout
    return study


@cache
def panel(name):
    cases = PANELS[name]
    parent = stations.stage() if name == "depth" else cases.stage()
    test = fit.cap.parent.isolated(check.source)
    test.cases, test.base = cases, parent.base
    test.SCRIPT = SCRIPT
    test.ORIGINAL, test.f = check.JOINT, fit
    test.RULES = (check.JOINT, *fit.ARMS)
    test.ARMS = {f"{k}-{a}": (k, a) for a in test.RULES for k in fit.FILES}
    test.runner = stage

    def locate(key):
        if key == check.TEACHER or test.ARMS[key][1] == check.JOINT:
            return parent.marker(key)
        return cases.ROOT / ("ready-" + key + ".json")

    test.marker = locate
    return test


def paired(depth):
    return panel("depth" if depth else "exhibits")


def paired_jobs(name):
    from campaign import Work

    test = panel(name)
    for w in test.jobs():
        if w.marker == test.cases.READY:
            continue
        key = w.command[-1]
        if key == check.TEACHER or test.ARMS[key][1] == check.JOINT:
            continue
        yield Work(
            f"ready-{name}-{key}", w.marker, (*w.command[:-1], name, key), w.requires
        )


def jobs(which):
    from campaign import Work

    for w in runner().jobs(which):
        yield Work(
            w.key.replace("clutter-", "ready-", 1), w.marker, w.command, w.requires
        )


def sequence():
    yield from fit.jobs()
    for bound, depth in zip(jobs(t.BOUND), paired_jobs("depth"), strict=True):
        yield bound
        yield depth
    yield from jobs(t.TRANSFER)
    for name in ("voltage", "reworded", "exhibits"):
        yield from paired_jobs(name)
    yield from jobs(PLAY)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 3 and sys.argv[1] in PANELS:
            panel(sys.argv[1]).experiment().run(sys.argv[2])
        else:
            stage(sys.argv[1]).run(*sys.argv[1:])
