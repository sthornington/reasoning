"""Run each frozen deployment twice on the newly registered questions and games."""

import subprocess
import sys
from pathlib import Path

import dense_fresh as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

b, p, live = f.b, f.p, f.live


def marker(k, arm):
    f.reference(k, arm)
    return f.ROOT / (k + "-" + arm + ".json")


def views(k, arm, study):
    (qs, games, mapping), spec, encoded = study
    reg = spec["data"]
    native = p.built()
    if (
        native["binary"] != reg["binary"]
        or reg["order"] != digest(b.indices(b.CHANGED))
        or live.BUDGET != reg["budget"]
        or live.pr.CONTEXT != 1536
    ):
        raise ValueError("Changed comparison")
    files = reg["files"][k + "-" + arm]
    ids = {(live.DIRECT, q.prompt): i for i, q in enumerate(qs)}
    if len(ids) != 224 or len(games) != 24:
        raise ValueError("Invalid panel")
    orders = {}
    for mode in p.ORDERS:
        iq, ig = b.indices(mode)
        inputs = ([qs[j] for j in iq], [games[j] for j in ig], mapping)
        plan = {
            **files,
            "mode": "reserve",
            "role": f"fresh-{k}-{arm}-{mode}",
            "budget": live.BUDGET,
            "batch": live.BATCH,
            "controller": [live.reserve.CAP, live.reserve.END, live.reserve.LIMIT],
            "cases": digest(inputs[0]),
            "layouts": digest((live.GAME, inputs[1])),
            "inputs": encoded,
            "native": native,
        }
        live.verify_panel_inputs(plan, inputs)
        orders[mode] = (plan, inputs, ig)
    return orders, ids


def layout(k, arm, study=None):
    study = study or f.dataset()
    f.teacher(study)
    src = b.source(arm)
    src.study.checked(src.study.key(k, arm), b.t.v.TOOLS)
    orders, ids = views(k, arm, study)
    model, adapter = b.t.a.p.paths(k)[0], src.adapter(k, arm)
    cfg = {
        "runtime": p.runtime(),
        "driver": checksum(Path(__file__)),
        "registration": study[1]["digest"],
        "plans": {mode: inputs[0] for mode, inputs in orders.items()},
        "teacher": read(f.TEACHER)["checksum"],
        "bytes": model.stat().st_size + adapter.stat().st_size,
    }
    return cfg, orders, ids, model, adapter


def verify(setup):
    cfg, orders, _, model, adapter = setup
    plan = orders[b.FIRST][0]
    if (
        checksum(model) != plan["model"]
        or checksum(adapter) != plan["adapter"]
        or p.built() != plan["native"]
        or p.runtime() != cfg["runtime"]
        or checksum(Path(__file__)) != cfg["driver"]
        or f.seal()["digest"] != cfg["registration"]
    ):
        raise ValueError("Changed deployment")


def checked(k, arm, study):
    setup = layout(k, arm, study)
    verify(setup)
    return setup[0], *p.checked(arm, marker(k, arm), setup)


def run(k, arm):
    dest = marker(k, arm)
    setup = layout(k, arm)
    verify(setup)
    if dest.exists():
        return p.checked(arm, dest, setup)
    cfg, orders, ids, model, adapter = setup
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
                plan, inputs, _ = orders[mode]
                data[mode] = p.collect(proc, ids, mode, plan, inputs)
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Incomplete run")
        finally:
            if proc.poll() is None:
                proc.terminate()
    log_text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in log_text:
        raise ValueError("Unexpected placement")
    for panel in data.values():
        panel["buffers"] = p.budgets(log_text, arm, adapter=True)
        panel["checksum"] = digest(panel)
    verify(setup)
    f.c.save(dest, cfg, data, lambda z: p.checked(arm, z, setup))
    print(
        "Verified",
        k,
        arm,
        "changed trajectories",
        sum(bool(v) for v in data[b.CHANGED]["divergence"]),
        flush=True,
    )


def jobs():
    from campaign import Work

    base = (*f.c.d.job().command[:-2], "dense_fresh_trial.py")
    for k, arm in f.FILES:
        yield Work(
            "fresh-" + k + "-" + arm,
            marker(k, arm),
            (*base, k, arm),
            (f.TEACHER, p.READY, f.reference(k, arm), f.INPUTS, f.SEAL),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
