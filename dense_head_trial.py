"""Load physically compact attention files for two-order autonomous evaluation."""

import subprocess
import sys
from pathlib import Path

import dense_head_first_score as first
import dense_head_probe as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p = t.s.p
b = p.b
ROOT = t.ROOT / "autonomous"
ARMS = (*t.h.ARMS, *first.w.NEW)


def marker(k):
    if k not in ARMS:
        raise ValueError("Unknown query file")
    return ROOT / (k + ".json")


def setup(k, panel):
    marker(k)
    cfg, views, ids, _, adapter = p.layout(b.DUAL, panel)
    if k in first.w.NEW:
        model = first.w.model(k)
        weights = first.w.checked()[k]["weights"]
        first.checked()
        diagnostic = first.SCORE
    else:
        model = t.out.file(k)
        weights = t.out.checked()[k]["model"]
        diagnostic = t.SCORE
    for mode, (plan, _, _) in views.items():
        plan.update(model=weights, role="head-" + k + "-" + mode)
    cfg.update(
        driver=checksum(Path(__file__)),
        arm=k,
        plans={m: v[0] for m, v in views.items()},
        bytes=model.stat().st_size + adapter.stat().st_size,
        diagnostic=read(diagnostic)["digest"],
        base=read(p.marker(b.DUAL))["digest"],
    )
    return cfg, views, ids, model, adapter


def verify(layout):
    cfg, _, _, model, adapter = layout
    plan = cfg["plans"][b.FIRST]
    if (
        checksum(model) != plan["model"]
        or checksum(adapter) != plan["adapter"]
        or p.built() != plan["native"]
        or cfg["runtime"] != p.runtime()
        or cfg["driver"] != checksum(Path(__file__))
    ):
        raise ValueError("Unknown deployment")


def checked(k, panel=None):
    layout = setup(k, panel or p.h.dataset())
    verify(layout)
    return p.checked(b.DUAL, marker(k), layout)


def run(k):
    dest = marker(k)
    if dest.exists():
        return checked(k)
    t.summaries()
    layout = setup(k, p.h.dataset())
    cfg, views, ids, model, adapter = layout
    verify(layout)
    ROOT.mkdir(exist_ok=True, parents=True)
    log = dest.with_suffix(".log")
    data = {}
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(p.EXE), str(model), str(adapter)],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            if proc.stdout.readline().strip() != "READY":
                raise ValueError("Startup failed")
            for mode in p.ORDERS:
                plan, inputs, _ = views[mode]
                data[mode] = p.collect(proc, ids, mode, plan, inputs)
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Incomplete run")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Unexpected placement")
    for doc in data.values():
        doc["buffers"] = p.budgets(text, b.DUAL, adapter=True)
        doc["checksum"] = digest(doc)
    verify(layout)
    t.s.c.save(dest, cfg, data, lambda file: p.checked(b.DUAL, file, layout))
    print(
        "Verified compact model",
        k,
        "path changes",
        sum(bool(x) for x in data[b.CHANGED]["divergence"]),
        flush=True,
    )


def jobs():
    from campaign import Work

    base = (*t.s.c.d.job().command[:-2], "dense_head_trial.py")
    for k in ARMS:
        dependencies = (
            (first.SCORE, marker(k.split("-")[0])) if k in first.w.NEW else ()
        )
        yield Work(
            "head-trial-" + k,
            marker(k),
            (*base, k),
            (t.SCORE, p.marker(b.DUAL), p.h.marker(p.h.TEACHER), *dependencies),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
