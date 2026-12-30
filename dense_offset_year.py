"""Test the frozen layer choices at equal action budgets across a different year."""

import sys
from pathlib import Path

import dense_offset_trial as trial
import dense_repair_year as y
from binding_portable import checksum
from skills_probe import digest
from width_study import read

cut, v, prior = trial.cut, trial.v, trial.prior
MODE = y.MODE
ROOT = cut.ROOT / "year"
START, RESET = "start", "reopen"
ORDER = (START, cut.CHOSEN, cut.WEAK, cut.CYCLE, RESET)


def key(k, arm):
    if k not in cut.f.CUTS or arm not in ORDER:
        raise ValueError("Unregistered year file")
    return k + "/" + arm


def marker(k, arm):
    return ROOT / (key(k, arm).replace("/", "-") + ".json")


def source(k, arm):
    key(k, arm)
    if arm in (START, RESET):
        role = prior.e.OWN if k == cut.C else prior.e.MOVED
        return prior.e.path(k, role), prior.marker(k, role, v.TOOLS)
    return cut.path(k, arm), trial.study.marker(k, arm, v.TOOLS)


def config(name, mode):
    k, arm = name.split("/")
    _, file = source(k, arm)
    if arm in (START, RESET):
        role = prior.e.OWN if k == cut.C else prior.e.MOVED
        src = prior.config(prior.key(k, role), v.TOOLS)
    else:
        src = trial.study.config(name, v.TOOLS)
    y.t.groups(read(file), src)
    start = y.t.config(y.PARENT, MODE)
    if (
        mode != MODE
        or start["panel"] != MODE
        or start["mode"] != "direct"
        or start["budget"] != 24
        or y.season.config("teacher")["limit"] != 24
        or src["adapter"] is not None
    ):
        raise ValueError("Changed panel, budget or starting file")
    return {
        **start,
        "model": src["model"],
        "adapter": None,
        "driver": checksum(Path(__file__)),
        "role": f"offset-year-{k}-{arm}",
        "direct": checksum(file),
        "teacher": read(y.season.marker("teacher"))["digest"],
    }


def checked(name, mode, file=None):
    k, arm = name.split("/")
    doc = read(file or marker(k, arm))
    if doc["config"] != config(name, mode) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Mismatched year run")
    # Each deployment is a different standalone model. Use the paired year
    # evaluator and compare the reopening to this layout's own starting file.
    raw = y.t.search.year.values(doc["data"])
    if arm == RESET:
        checked(key(k, START), mode)
        original = read(marker(k, START))
        if y.t.replay(original, "direct") != y.t.replay(doc, "direct"):
            raise ValueError("Restoring the original changed actions")
    return {
        task: scores
        for task, (_, scores) in y.t.search.year.other.categories(raw).items()
    }


def run(k, arm):
    name = key(k, arm)
    file = marker(k, arm)
    if file.exists():
        return checked(name, MODE)
    y.season.checked("teacher")
    y.t.checked(y.PARENT, MODE)
    model, _ = source(k, arm)
    y.t.evaluate(name, MODE, model, file, None, config, checked)


def jobs():
    from campaign import Work

    for i, arm in enumerate(ORDER):
        for k in cut.f.CUTS:
            req = [
                source(k, arm)[1],
                y.season.marker("teacher"),
                y.t.marker(y.PARENT, MODE),
            ]
            if i:
                req.append(marker(k, ORDER[i - 1]))
            yield Work(
                f"offset-year-{k}-{arm}",
                marker(k, arm),
                (*prior.i.c.d.job().command[:-2], "dense_offset_year.py", k, arm),
                tuple(req),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
