"""Apply the unchanged complete-response teacher to the reallocated files."""

import sys
from functools import lru_cache
from pathlib import Path

import dense_rebalance_trial as deploy
from binding_portable import checksum
from width_study import read

parent, t = deploy.parent, deploy.t
SCRIPT = "dense_rebalance_teach.py"
CAPTURE, FIT, PLAY = "capture", "fit", deploy.PLAY
METHODS = (CAPTURE, FIT, *t.PANELS, PLAY)


@lru_cache(maxsize=2)
def stages(budget):
    before, baseline = deploy.stages(budget)
    original = parent.compact
    cap = parent.isolated(original.f.ac)
    cap.FILES = before.pack.KEYS
    cap.ROOT = before.pack.ROOT / "actions"
    cap.prior = before
    previous = cap.config

    def config(k):
        cfg, files = previous(k)
        anchor = read(original.f.ac.marker("peak-23"))["config"]
        if cfg["inputs"] != anchor["inputs"] or cfg["teacher"] != anchor["teacher"]:
            raise ValueError("Changed teacher inputs")
        return {
            **cfg,
            "allocator": checksum(Path(__file__)),
            "files": read(before.pack.DONE)["digest"],
        }, files

    cap.config = config
    fit = parent.isolated(original.f)
    fit.ac = cap
    trial = parent.isolated(original.action)
    trial.prior = before
    trial.f = fit
    broad = parent.isolated(original)
    broad.action, broad.base, broad.f = trial, baseline, fit
    return cap, fit, trial, broad


def compare(budget, k):
    cap = stages(budget)[0]
    new = cap.checked(k)
    old = parent.compact.f.ac.checked("peak-23")
    if new["tokens"] != old["tokens"] or [r[:4] for r in new["records"]] != [
        r[:4] for r in old["records"]
    ]:
        raise ValueError("Different response labels")
    return new


def jobs(budget, phase):
    from campaign import Work

    cap, fit, trial, broad = stages(budget)
    if phase == CAPTURE:
        for s in cap.jobs():
            yield Work(
                "rebalance-" + s.key,
                s.marker,
                (*s.command[:-2], SCRIPT, str(budget), phase, s.command[-1]),
                (*s.requires, parent.compact.f.ac.marker("peak-23")),
            )
    elif phase == FIT:
        for k in cap.FILES:
            yield Work(
                "rebalance-action-fit-" + k,
                fit.marker(k),
                (
                    "flock",
                    ".local/action-fit.lock",
                    "./run-block-cut",
                    "--rebalance-teach",
                    str(budget),
                    phase,
                    k,
                ),
                (cap.marker(k),),
            )
    elif phase in t.PANELS:
        for s in trial.jobs(phase):
            yield Work(
                "rebalance-" + s.key,
                s.marker,
                (*s.command[:-4], SCRIPT, str(budget), phase, *s.command[-3:-1]),
                s.requires,
            )
    elif phase == PLAY:
        for s in broad.jobs():
            yield Work(
                "rebalance-" + s.key,
                s.marker,
                (*s.command[:-3], SCRIPT, str(budget), phase, *s.command[-2:]),
                s.requires,
            )
    else:
        raise ValueError("Unknown test")


def run(budget, phase, k, *args):
    cap, fit, trial, broad = stages(budget)
    if phase == CAPTURE:
        cap.capture(k)
        return compare(budget, k)
    if phase == FIT:
        compare(budget, k)
        return fit.run(k)
    if phase == PLAY:
        return broad.run(k, *args)
    if phase in t.PANELS:
        return trial.run(k, *args, phase)
    raise ValueError("Wrong test")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(int(sys.argv[1]), *sys.argv[2:])
