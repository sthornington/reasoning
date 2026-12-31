"""Exploratory paired replay of two crossed adapter segments on the same frozen draw."""

import sys
from functools import cache
from pathlib import Path

import dense_joint_bridge as j
from binding_portable import checksum
from width_study import read

d, s = j.d, j.d.t.s
TOOLS = s.TOOLS
SCRIPT = Path(__file__)


def ref(w):
    if w == j.WIDE:
        return s, s.p.BASE
    if w == j.NARROW:
        return d.t, w
    raise ValueError("Unknown width")


def pin(w, m):
    data = j.c.load(j.DONE, j.config())
    if data["parent-joint"] != j.source.frozen()["wide-joint"]:
        raise ValueError("Not the frozen Joint deployment")
    return data[j.key(w, m)]


def identities(w, m):
    return {
        "exchange": checksum(SCRIPT),
        "fixed": read(j.DONE)["digest"],
        "label": j.key(w, m),
        "exploratory": True,
        **pin(w, m),
    }


def tool_marker(w, m):
    return j.ROOT / (j.key(w, m) + "-tools.json")


def tool_config(w, m):
    previous, a = ref(w)
    cfg = previous.config(a, TOOLS)
    base = pin(w, j.RESTORE)
    if any(cfg[k] != base[k] for k in ("model", "adapter")):
        raise ValueError("Reference changed")
    return {**cfg, **identities(w, m), "role": "bridge-" + j.key(w, m)}


def tool_checked(w, m, file=None):
    doc = read(file or tool_marker(w, m))
    results = s.t.groups(doc, tool_config(w, m))
    if m == j.RESTORE:
        previous, a = ref(w)
        if s.t.replay(read(previous.marker(a, TOOLS)), "direct") != s.t.replay(
            doc, "direct"
        ):
            raise ValueError("Original trajectories failed to repeat")
    return results


def tools(w, m):
    dest = tool_marker(w, m)
    if dest.exists():
        return tool_checked(w, m)
    model, adapter = j.files(w, m)

    def setup(_k, _task):
        return tool_config(w, m)

    def check(_k, _task, file):
        if checksum(adapter) != pin(w, m)["adapter"]:
            raise ValueError("Adapter changed")
        return tool_checked(w, m, file)

    check_hash = checksum(adapter)
    if check_hash != pin(w, m)["adapter"]:
        raise ValueError("Unexpected adapter")
    s.t.evaluate(w, TOOLS, model, dest, adapter, setup, check)


def marker(w, m):
    if m == j.RESTORE:
        raise ValueError("Use the existing reasoning reference")
    return j.ROOT / (j.key(w, m) + "-reason.json")


def layout(w, m, study=None):
    marker(w, m)
    bench = d.draw().suite()
    study = study or bench.dataset()
    bench.teacher(study)
    tool_checked(w, m)
    cfg = identities(w, m)
    trial = d.previous.previous
    # The old registration stays immutable. Copy only each runtime plan.
    initial, ids = trial.views(d.KEY, w, study)
    orders = {}
    for mode, (plan, inputs, ig) in initial.items():
        new = {
            **plan,
            "adapter": cfg["adapter"],
            "role": "bridge-" + j.key(w, m) + "-" + mode,
        }
        if new["model"] != cfg["model"]:
            raise ValueError("Different base")
        bench.live.verify_panel_inputs(new, inputs)
        orders[mode] = (new, inputs, ig)
    cfg.update(
        driver=checksum(Path(trial.__file__)),
        runtime=bench.p.runtime(),
        registration=study[1]["digest"],
        plans={mode: inputs[0] for mode, inputs in orders.items()},
        teacher=read(d.TEACHER)["checksum"],
        search=read(tool_marker(w, m))["digest"],
    )
    return cfg, orders, ids, *j.files(w, m)


@cache
def runner():
    trial = d.previous.isolate(d.previous.previous)
    trial.f = d.draw().suite()
    trial.marker, trial.layout = marker, layout
    return trial


def jobs():
    from campaign import Work

    yield Work(
        "bridge-exports",
        j.DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--joint-bridge"),
        (j.source.FROZEN, d.FROZEN, d.SEAL),
    )
    gpu = d.c.d.job().command[:-2]
    for m in j.ARMS:
        for w in j.WIDTHS:
            original, a = ref(w)
            deps = [j.DONE, original.marker(a, TOOLS)]
            if m == j.RESTORE:
                deps.extend(tool_marker(w, v) for v in j.ARMS[:-1])
            yield Work(
                "bridge-tools-" + j.key(w, m),
                tool_marker(w, m),
                (*gpu, SCRIPT.name, TOOLS, w, m),
                tuple(deps),
            )
    for m in j.ARMS[:-1]:
        for w in j.WIDTHS:
            yield Work(
                "bridge-reason-" + j.key(w, m),
                marker(w, m),
                (*gpu, SCRIPT.name, "reason", w, m),
                (
                    j.DONE,
                    tool_marker(w, j.RESTORE),
                    tool_marker(w, m),
                    d.marker(d.KEY, w),
                    d.TEACHER,
                    d.SEAL,
                    d.INPUTS,
                    d.f.p.READY,
                ),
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
            raise ValueError("Unknown task")
