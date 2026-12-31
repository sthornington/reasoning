"""Check record order, autonomous paths and supplied evidence on deployed files."""

import math
import subprocess
import sys
from pathlib import Path

import dense_axis_files as f
import dense_axis_order as o
import dense_boundary_trial as b
import dense_card_engine as e
import dense_number_history as h
from binding_portable import checksum
from skills_probe import digest
from width_study import read

u, c = e.u, e.c
ROOT = f.ROOT / "actions"
REFS = (u.D, u.UNION, u.C)
RESET = "axis-reopen"
ORDER = (*REFS, *f.RULES, RESET)


def marker(arm):
    if arm not in ORDER:
        raise ValueError("Unknown placement")
    return ROOT / (arm + ".json")


def layout(arm):
    name = u.D if arm == RESET else arm
    rec, paths = f.verify(name)
    spec = e.config(u.D)
    if spec["switch"] != "0\n":
        raise ValueError("Expected static reference")
    spec.update(
        trial=checksum(Path(__file__)),
        prompts=read(o.INPUTS)["digest"],
        order_protocol=o.cfg(),
        file=arm,
        owner=rec.get("owner", name),
        **{k: rec[k] for k in ("model", "adapter", "parameters", "bytes")},
    )
    if arm in f.RULES:
        spec.update(
            verified=read(f.TEST)["digest"],
            exports=read(f.FILES)["digest"],
            history=checksum(Path(h.__file__)),
            contexts=digest([x[3] for x in h.inputs()[0]]),
            boundary=b.cases.cfg(),
            parser=checksum(Path(b.n.d.e.task.__file__)),
            boundary_code=checksum(Path(b.__file__)),
            boundary_tokens=read(b.cases.READY)["digest"],
        )
    return spec, paths


def order_score(items, runs, prior=None):
    if set(runs) != set(e.ORDERS):
        raise ValueError("Incomplete order control")
    rows = runs[e.ORDERS[0]]["outputs"]
    for run in runs.values():
        if (
            not math.isfinite(run["seconds"])
            or run["seconds"] <= 0
            or run["tokens"] != sum(r[1] for r in rows)
            or run["outputs"] != rows
            or any(
                not 1 <= n <= 24 or (not done and (n != 24 or text))
                for text, n, done in rows
            )
        ):
            raise ValueError("Changed actions or invalid costs")
    if prior is not None and rows != prior:
        raise ValueError("Changed reopened file")
    return o.assess(items, rows)


def validate(cfg, data):
    arm, owner = cfg["file"], cfg["owner"]
    ref = None
    if owner != arm and owner in ORDER:
        ref = checked(owner)[1]
    buffers = data["buffers"]
    if set(buffers) != {"model", "adapter", "KV", "compute"} or not all(
        math.isfinite(v) and v > 0 for v in buffers.values()
    ):
        raise ValueError("Invalid memory")
    first = e.ORDERS[0]
    prior = ref["order"][first]["outputs"] if ref else None
    scores = {"order": order_score(list(o.cases()), data["order"], prior)}
    if arm in f.RULES:
        if data["catalog"]["buffers"] != buffers:
            raise ValueError("Wrong buffers")
        hits, doc = e.validate(cfg, data["catalog"])[e.STATIC]
        rows = [v for panel in e.v.replay(doc, "direct") for v in panel]
        scores["search"] = hits
        scores["history"] = h.validate(data["history"], (*h.inputs(), rows, hits))
        before = None
        if owner != arm:
            if owner in f.RULES:
                old = ref["catalog"]["runs"][e.STATIC][first]["data"]
                previous = e.wrap(cfg, old)
                if (
                    ref["history"][first]["outputs"]
                    != data["history"][first]["outputs"]
                ):
                    raise ValueError("Reused history changed")
                before = ref["boundary"][first]["rows"]
            else:
                if owner in h.n.METHODS:
                    previous = h.a.checked(owner)[2][1]
                else:
                    previous = e.checked(owner)[2][e.STATIC][1]
                if owner in b.ORDER:
                    before = b.checked(owner)[1]["trials"][first]["rows"]
            if e.v.replay(previous, "direct") != e.v.replay(doc, "direct"):
                raise ValueError("Reused tool actions changed")
        scores["boundary"] = b.validate(
            {"arm": arm}, {"trials": data["boundary"], "buffers": buffers}, before
        )[first]
    return scores


def checked(arm, path=None):
    cfg = layout(arm)[0]
    data = c.load(path or marker(arm), cfg)
    return cfg, data, validate(cfg, data)


def collect(runner, arm):
    requests, indices = o.distinct(list(o.cases()))
    sequences = [runner.tokens(*q) for q in requests]
    if [sequences[i] for i in indices] != o.inputs():
        raise ValueError("Wrong native tokens")

    def both(prompts):
        trials = {}
        for order in e.ORDERS:
            model = e.Policy(runner, e.STATIC, order)
            outputs = [list(x) for x in model.generate(prompts, 24)]
            trials[order] = {
                "outputs": outputs,
                "seconds": model.seconds,
                "tokens": model.tokens,
            }
        return trials

    data = {"order": both(requests)}
    if arm in f.RULES:
        xs = b.cases.checked()
        questions = b.prompts()
        if any(
            runner.tokens(*q) != prefix
            for q, (prefix, _) in zip(questions, xs, strict=True)
        ):
            raise ValueError("Wrong boundary tokens")
        data["boundary"] = {
            k: b.trial(e.Policy(runner, e.STATIC, k), questions, 24) for k in e.ORDERS
        }
        data["history"] = both([q[3] for q in h.inputs()[0]])
        data["catalog"] = {
            "working": runner.memory,
            "runs": {e.STATIC: {k: e.collect(runner, e.STATIC, k) for k in e.ORDERS}},
        }
    return data


def run(arm):
    dst = marker(arm)
    if dst.exists():
        return checked(arm)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, files = layout(arm)
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(e.EXE), *map(str, files)],
            env=e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            runner = e.Engine(proc, cfg["switch"])
            data = collect(runner, arm)
            runner.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Native shutdown failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text or layout(arm) != (cfg, files):
        raise ValueError("Wrong deployment")
    buffers = e.t.p.budgets(text, e.t.b.DUAL, adapter=True)
    data["buffers"] = buffers
    if "catalog" in data:
        data["catalog"]["buffers"] = buffers
        for trial in data["catalog"]["runs"][e.STATIC].values():
            trial["data"]["buffers"] = buffers
    c.save(dst, cfg, data, lambda p: checked(arm, p))
    print("Verified", arm, "unique prompts", o.UNIQUE, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "axis-order-inputs",
        o.INPUTS,
        ("./torch-run", "dense_axis_order.py"),
        (o.a.INPUTS,),
    )
    cmd = (*f.m.rank.g.c.d.job().command[:-2], "dense_axis_trial.py")
    for i, arm in enumerate(ORDER):
        needs = (o.INPUTS, e.BUILD, u.DONE)
        if arm not in REFS:
            needs += (f.TEST, *(marker(k) for k in ORDER[:i]))
        yield Work("axis-order-" + arm, marker(arm), (*cmd, arm), needs)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
