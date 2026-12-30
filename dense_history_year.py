"""Retest the frozen history adapters on the same year as the layer swaps."""

import sys
from pathlib import Path

import dense_history_trial as t
import dense_offset_year as base
from binding_portable import checksum
from skills_probe import digest
from width_study import read

y, MODE, START = base.y, base.MODE, base.START
ROOT = t.fit.ROOT / "year"
ORDER = (START, *t.ORDER)
CHOSEN, WEAK, CYCLE = t.fit.ARMS


def key(k, arm):
    if arm == START:
        return base.key(k, START)
    return t.key(k, arm)


def marker(k, arm):
    if arm == START:
        return base.marker(k, START)
    return ROOT / (key(k, arm).replace("/", "-") + ".json")


def config(name, mode):
    k, arm = name.split("/")
    start = base.config(base.key(k, START), mode)
    if arm == START:
        return start
    src = t.config(name, t.v.TOOLS)
    file = t.marker(k, arm, t.v.TOOLS)
    y.t.groups(read(file), src)
    if src["model"] != start["model"] or (src["adapter"] is None) != (arm == t.RESET):
        raise ValueError("Mismatched base or adapter")
    return {
        **start,
        "adapter": src["adapter"],
        "driver": checksum(Path(__file__)),
        "role": f"history-year-{k}-{arm}",
        "original": checksum(marker(k, START)),
        "direct": checksum(file),
    }


def checked(name, mode, file=None):
    k, arm = name.split("/")
    if arm == START:
        return base.checked(name, mode, file)
    doc = read(file or marker(k, arm))
    cfg = config(name, mode)
    if arm != t.RESET:
        return y.t.groups(doc, cfg)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed history restoration")
    original = base.checked(key(k, START), mode)
    before = read(marker(k, START))
    y.t.search.year.values(doc["data"])
    if y.t.replay(doc, "direct") != y.t.replay(before, "direct"):
        raise ValueError("Restoring starting file changed actions")
    return original


def run(k, arm):
    name, dest = key(k, arm), marker(k, arm)
    if dest.exists():
        return checked(name, MODE)
    base.checked(key(k, START), MODE)
    y.season.checked("teacher")
    t.checked(name, t.v.TOOLS)
    model, _ = base.source(k, START)
    adapter = None if arm == t.RESET else t.fit.path(k, arm)
    y.t.evaluate(name, MODE, model, dest, adapter, config, checked)


def jobs():
    from campaign import Work

    for i, arm in enumerate(t.ORDER):
        for k in t.fit.f.CUTS:
            yield Work(
                f"history-year-{k}-{arm}",
                marker(k, arm),
                (*base.prior.i.c.d.job().command[:-2], "dense_history_year.py", k, arm),
                (
                    t.marker(k, arm, t.v.TOOLS),
                    *((marker(k, ORDER[i]),) if i else ()),
                    marker(k, START),
                    base.marker(k, base.cut.CHOSEN),
                    y.season.marker("teacher"),
                ),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
