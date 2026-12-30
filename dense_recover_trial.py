"""Run real trajectories and measure final residuals after physically deleting groups."""

import math
import sys
from array import array
from pathlib import Path

import dense_recover_pack as p
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c = p.c
t, h = c.t, c.h
TRACE, TOOLS, THINK = "residual", "tools", "reason"
ORDER = (*p.ARMS, p.RESET)


def marker(k, task):
    if task not in (TRACE, TOOLS, THINK) or k not in (
        ORDER if task == TRACE else p.ORDER
    ):
        raise ValueError("Unknown trial")
    return p.ROOT / (task + "-" + k + ".json")


def config(k, task, inputs=None):
    marker(k, task)
    src = t.config(c.PARENT, TOOLS)
    current = src if k in (p.BASE, p.RESET) else p.files()["files"][k]
    spec = {
        "driver": checksum(Path(__file__)),
        "role": "recoverable-" + k,
        "trial": task,
        "model": current["model"],
        "adapter": current["adapter"],
        "experiment": read(p.DONE)["digest"],
        "widths": [p.f.FULL if k in (p.BASE, p.RESET) else p.f.WIDTH] * 26,
    }
    if task == THINK:
        args = h.config(c.PARENT, inputs if inputs is not None else h.dataset())
    else:
        args = src
    return {**args, **spec}


def vectors(path, skip):
    rows = []
    with path.open("rb") as fp:
        for j in range(skip, skip + 256):
            fp.seek(j * c.trace.STRIDE + (52 - 1) * 3072 * 4)
            values = array("f")
            values.fromfile(fp, 3072)
            if not all(map(math.isfinite, values)):
                raise ValueError("Invalid residual")
            rows.append(values)
    return rows


def error(x, y):
    if (
        len(x) != 256
        or len(y) != 256
        or not len(x[0])
        or any(len(r) != len(x[0]) for r in [*x, *y])
    ):
        raise ValueError("Unpaired residuals")

    def ratio(pairs):
        a, b = 0.0, 0.0
        for i, j in pairs:
            if j is None:
                left = x[i]
                right = y[i]
            else:
                left = [u - v for u, v in zip(x[i], x[j], strict=True)]
                right = [u - v for u, v in zip(y[i], y[j], strict=True)]
            a += sum((v - u) ** 2 for u, v in zip(left, right, strict=True))
            b += sum(u * u for u in left)
        if not b > 0:
            raise ValueError("Undefined relative error")
        return a / b

    raw = [ratio((i, None) for i in range(j, j + 64)) for j in range(0, 256, 64)]
    pairs = [ratio((i, i + 1) for i in range(j, j + 64, 2)) for j in (0, 64, 128)]
    pairs.append(
        ratio(
            (j + a, j + b)
            for j in range(192, 256, 8)
            for a, b in ((0, 2), (0, 4), (3, 6), (7, 5))
        )
    )
    return [sum(raw) / 4, sum(pairs) / 4]


def traced(k, file=None):
    dest = marker(k, TRACE)
    raw = dest.with_suffix(".bin")
    doc = c.load(file or dest, config(k, TRACE))
    if (
        raw.stat().st_size != 256 * c.trace.STRIDE
        or checksum(raw) != doc["states"]
        or len(doc["loss"]) != 2
        or not all(0 <= x < 1e8 for x in doc["loss"])
        or k == p.RESET
        and doc["loss"] != [0, 0]
    ):
        raise ValueError("Missing trace")
    return doc


def measure(k, dest):
    cfg = config(k, TRACE)
    base, tool = p.paths(k)
    raw = dest.with_suffix(".bin")
    c.checked()
    c.d.capture_file(base, cfg["model"], c.d.inputs(), raw, adapter=tool, held=True)
    if k == p.RESET:
        with c.BINARY.open("rb") as parent, raw.open("rb") as child:
            parent.seek(512 * c.trace.STRIDE)
            for _ in range(256):
                if parent.read(c.trace.STRIDE) != child.read(c.trace.STRIDE):
                    raise ValueError("Changed native trajectory")
    loss = error(vectors(c.BINARY, 512), vectors(raw, 0))
    c.save(
        dest, cfg, {"states": checksum(raw), "loss": loss}, lambda tmp: traced(k, tmp)
    )
    print("Verified whole-model residuals", k, loss, flush=True)


def checked(k, task, file=None, inputs=None):
    if task == TRACE:
        return traced(k, file)
    doc = read(file or marker(k, task))
    if task == TOOLS:
        result = t.groups(doc, config(k, task))
        if k in (p.BASE, p.RESET):
            prior = t.marker(c.PARENT, TOOLS) if k == p.BASE else marker(p.BASE, task)
            if t.replay(doc, "direct") != t.replay(read(prior), "direct"):
                raise ValueError("Parent tool actions changed")
        return result
    if inputs is None:
        inputs = h.dataset()
    specs = config(k, task, inputs)
    tool_doc = read(marker(k, TOOLS))
    if (
        any(
            tool_doc["config"][u] != specs[u]
            for u in ("adapter", "model", "experiment", "widths")
        )
        or digest(tool_doc["data"]) != tool_doc["digest"]
    ):
        raise ValueError("Deployment changed between tasks")
    qs, games, _ = inputs[0]
    h.live.verify_panel_inputs(specs, inputs[0])
    _, pairs, groups = h.live.check_panel(doc, specs, qs, games)
    if len(groups) != 7 or any(len(g) != 16 for g in groups.values()):
        raise ValueError("Missing question pairs")
    if k == p.RESET and t.replay(doc, "reserve") != t.replay(
        read(marker(p.BASE, task)), "reserve"
    ):
        raise ValueError("Failed to restore reasoning or games")
    scores = {name: {j for j in ids if pairs[j]} for name, ids in groups.items()}
    scores["unaided"] = set.union(*(scores[kind] for kind in h.UNAIDED))
    scores["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    return scores


def run(k, task):
    dest = marker(k, task)
    if dest.exists():
        return checked(k, task)
    p.verify(k)
    model, tool = p.paths(k)
    if task == TOOLS:
        t.evaluate(k, task, model, dest, tool, config, checked)
    elif task == TRACE:
        measure(k, dest)
    else:
        inputs = h.dataset()
        cfg = config(k, task, inputs)
        tmp = dest.with_suffix(".pending.json")
        h.live.run_plan(
            tmp,
            cfg,
            model_path=model,
            executable=t.search.c.m.runtime.SERVER,
            adapter=tool,
            panel_inputs=inputs[0],
        )
        p.verify(k)
        totals = checked(k, task, tmp, inputs)
        tmp.replace(dest)
        print(
            "Verified reasoning", k, {k: len(s) for k, s in totals.items()}, flush=True
        )


def jobs(task):
    from campaign import Work

    prev = {
        TRACE: p.DONE,
        TOOLS: marker(p.RESET, TRACE),
        THINK: marker(p.RESET, TOOLS),
    }[task]
    for k in ORDER if task == TRACE else p.ORDER:
        dest = marker(k, task)
        yield Work(
            "recoverable-" + task + "-" + k,
            dest,
            (*c.d.job().command[:-2], "dense_recover_trial.py", k, task),
            (prev,),
        )
        prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
