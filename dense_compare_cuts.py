"""Apply the frozen normalization experiment to physically narrower feed-forward layers."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_compare_trial as first
import dense_joint_budget as budget
import dense_rebalance_pack as pack
from binding_portable import checksum
from width_study import read

j = first.j
SCRIPT = Path(__file__)
ROOT = first.c.ROOT / "other"
CUTS = ("guided-23", "even", "guided-16")
BASE = "base"
STEPS = (BASE, *first.c.MODES, first.c.RESET)


def source(k):
    if k not in CUTS:
        raise ValueError("Unknown deployment")
    if k == budget.EVEN:
        return budget.DONE, budget.files(k, budget.BASE)
    p = pack.pack(int(k.split("-")[1]))
    return p.DONE, p.paths(k)


@cache
def stage(k):
    isolate = j.d.previous.isolate
    c, fit, t = map(isolate, (first.c, first.fit, first))
    c.ROOT = ROOT / k
    c.READY = c.ROOT / "exports.json"
    c.W = j.WIDE
    c.BASE = BASE
    fit.g = isolate(first.fit.g)
    fit.g.WIDTH = 3072
    fit.c = t.c = c
    t.fit = fit
    t.ROOT = c.ROOT / "trial"
    src, paths = source(k)
    c.t = SimpleNamespace(f=SimpleNamespace(compact_paths=lambda w: paths))

    def stamp():
        return {
            "replication": checksum(SCRIPT),
            "cut": k,
            "input_cut": read(src)["digest"],
        }

    def identity(m):
        c.marker(m)
        ref = read(src)["data"]
        info = (ref["files"] if k == budget.EVEN else ref)[k]
        saved = {i: info[i] for i in ("parameters", "bytes", "model", "adapter")}
        if saved["bytes"] != sum(p.stat().st_size for p in paths):
            raise ValueError("Wrong source size")
        if m not in (BASE, c.RESET):
            saved["model"] = fit.checked()["files"][m]
        return saved

    c.identity = identity
    previous_check = fit.checked
    fit.checked = lambda file=c.READY, verify=False: previous_check(file, verify)
    old_trace, old_fit, old_trial = c.config, fit.config, t.config
    c.config = lambda m: {**old_trace(m), **stamp()}
    fit.config = lambda: {**old_fit(), **stamp()}
    t.config = lambda m, task: {**old_trial(m, task), **stamp()}

    def marker(m, task=t.HELD):
        if m == t.WIDE and task == t.HELD:
            return first.marker(m)
        if m not in STEPS or task not in (t.HELD, t.TOOLS):
            raise ValueError("Unknown test")
        return t.ROOT / (m + "-" + task + ".json")

    def scores(m, file=None):
        doc = read(file or marker(m, t.TOOLS))
        protocol = t.t.prior.base.s.t
        hits = protocol.groups(doc, t.config(m, t.TOOLS))
        if m == c.RESET:
            old, base = scores(BASE)
            if old != hits or protocol.replay(doc, "direct") != protocol.replay(
                base, "direct"
            ):
                raise ValueError("Failed tool rollback")
        return hits, doc

    t.marker = marker
    t.tool_checked = scores
    t.deployment = lambda m: (c.W, identity(m), (c.model(m), paths[1]))
    return t


def jobs():
    from campaign import Work

    gpu = (*j.c.d.job().command[:-2], SCRIPT.name)
    for k in CUTS:
        t = stage(k)
        c = t.c
        key = "compare-cut-" + k + "-"
        initial = (
            source(k)[0],
            first.marker(first.c.RESET),
            first.marker(first.c.RESET, t.TOOLS),
            c.s.READY,
            c.trace.BUILD,
            c.tr.marker(j.WIDE),
        )
        yield Work(key + "start", c.marker(BASE), (*gpu, k, "trace", BASE), initial)
        yield Work(
            key + "fit",
            c.READY,
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--compare-cuts",
                k,
                "fit",
                BASE,
            ),
            (c.marker(BASE),),
        )
        for task in ("trace", t.HELD, t.TOOLS):
            previous = (
                c.READY
                if task == "trace"
                else c.marker(c.RESET)
                if task == t.HELD
                else t.marker(c.RESET)
            )
            for m in STEPS[1:] if task == "trace" else STEPS:
                dest = c.marker(m) if task == "trace" else t.marker(m, task)
                yield Work(
                    key + task + "-" + m,
                    dest,
                    (*gpu, k, task, m),
                    (previous, c.READY) if previous != c.READY else (c.READY,),
                )
                previous = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        k, task, m = sys.argv[1:]
        t = stage(k)
        if task == "fit":
            t.fit.run()
        else:
            {"trace": t.c.run, t.HELD: t.run, t.TOOLS: t.tools}[task](m)
