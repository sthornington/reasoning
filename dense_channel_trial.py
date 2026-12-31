"""Compare actual decisions after transferring the fixed edits to channel-pruned files."""

import sys
from functools import cache
from pathlib import Path

import dense_channel_native as probe
import dense_joint_trial as bridge
from binding_portable import checksum
from width_study import read

a, d, s = probe.a, bridge.d, bridge.s
SCRIPT = Path(__file__)
RELOAD = "reload"
BROAD = (a.BASE, a.EARLY, a.HOLD)
EDITS = (*BROAD, a.START, a.BODY, *a.PAIR)
TOOLS = s.TOOLS


def source(m):
    if m == RELOAD:
        return a.BASE
    if m not in EDITS:
        raise ValueError("Unregistered edit")
    return m


def tool_marker(w, m):
    a.key(w, source(m))
    return a.ROOT / (w + "-" + m + "-tools.json")


def marker(w, m):
    if m not in BROAD:
        raise ValueError("No reasoning study")
    return a.ROOT / (a.key(w, m) + "-reason.json")


def identities(w, m):
    doc = a.c.load(a.DONE, a.config())
    rec = doc["files"][a.key(w, source(m))]
    return {
        **rec,
        "channels": checksum(SCRIPT),
        "exports": read(a.DONE)["digest"],
        "control": read(probe.marker(w))["digest"],
        "native": checksum(Path(probe.__file__)),
        "label": w + "-" + m,
        "exploratory": True,
    }


def tool_config(w, m):
    defaults = s.config(s.p.BASE, TOOLS)
    return {
        **defaults,
        **identities(w, m),
        "role": "channels-" + w + "-" + m,
        "method": "fixed-channels",
        "residual_width": 3072,
    }


def tool_checked(w, m, file=None):
    doc = read(file or tool_marker(w, m))
    result = s.t.groups(doc, tool_config(w, m))
    if m == RELOAD:
        old = read(tool_marker(w, a.BASE))
        s.t.groups(old, tool_config(w, a.BASE))
        if s.t.replay(doc, "direct") != s.t.replay(old, "direct"):
            raise ValueError("Search reload did not reproduce trajectories")
    return result


def tools(w, m):
    path = tool_marker(w, m)
    if path.is_file():
        return tool_checked(w, m)
    model, adapter = a.files(w, source(m))

    def setup(_k, _task):
        return tool_config(w, m)

    def check(_k, _task, f):
        if checksum(adapter) != identities(w, m)["adapter"]:
            raise ValueError("Changed compact adapter")
        return tool_checked(w, m, f)

    s.t.evaluate(w, TOOLS, model, path, adapter, setup, check)


def layout(w, m, study=None):
    marker(w, m)
    bench = d.draw().suite()
    study = study or bench.dataset()
    bench.teacher(study)
    tool_checked(w, m)
    tool_checked(w, RELOAD)
    cfg = identities(w, m)
    trial = d.previous.previous
    initial, ids = trial.views(d.KEY, d.PARENT, study)
    orders = {}
    for mode, (plan, inputs, ig) in initial.items():
        new = {
            **plan,
            "model": cfg["model"],
            "adapter": cfg["adapter"],
            "role": "channels-" + w + "-" + m + "-" + mode,
        }
        bench.live.verify_panel_inputs(new, inputs)
        orders[mode] = (new, inputs, ig)
    cfg.update(
        driver=checksum(Path(trial.__file__)),
        runtime=bench.p.runtime(),
        registration=study[1]["digest"],
        plans={mode: q[0] for mode, q in orders.items()},
        teacher=read(d.TEACHER)["checksum"],
        search=read(tool_marker(w, m))["digest"],
        reload=read(tool_marker(w, RELOAD))["digest"],
    )
    return cfg, orders, ids, *a.files(w, m)


@cache
def runner():
    trial = d.previous.isolate(d.previous.previous)
    trial.f = d.draw().suite()
    trial.marker, trial.layout = marker, layout
    return trial


def jobs():
    from campaign import Work

    gpu = (*a.c.d.job().command[:-2], SCRIPT.name)
    for m in (*EDITS, RELOAD):
        for w in a.WIDTHS:
            deps = [a.DONE, probe.marker(w)]
            if m != a.BASE:
                deps.append(tool_marker(w, a.BASE))
            if m == RELOAD:
                deps.extend(tool_marker(w, k) for k in EDITS[1:])
            yield Work(
                "channel-tools-" + w + "-" + m,
                tool_marker(w, m),
                (*gpu, TOOLS, w, m),
                tuple(deps),
            )
    for m in BROAD:
        for w in a.WIDTHS:
            deps = [
                a.DONE,
                probe.marker(w),
                tool_marker(w, m),
                tool_marker(w, RELOAD),
                d.TEACHER,
                d.SEAL,
                d.INPUTS,
                d.f.p.READY,
            ]
            if m != a.BASE:
                deps.append(marker(w, a.BASE))
            yield Work(
                "channel-reason-" + a.key(w, m),
                marker(w, m),
                (*gpu, "reason", w, m),
                tuple(deps),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        task, w, m = sys.argv[1:]
        if task == TOOLS:
            tools(w, m)
        elif task == "reason":
            runner().run(w, m)
        else:
            raise ValueError("Unregistered experiment")
