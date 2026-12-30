"""Test frozen deduction adapters with unchanged search and unassisted runners."""

import subprocess
import sys
from pathlib import Path

import dense_fresh_trial as ref
import dense_partial_trial as partial
from binding_portable import checksum
from skills_probe import digest
from width_study import read

z, b, p, f = partial.z, ref.b, ref.p, ref.f
v = b.t.v
ROOT = z.ROOT / "breadth"
BASE = b.source(b.DUAL).study
START = z.START
ARMS = (z.SELF, z.SWAP)
RESET = "reset"
TOOLS = v.TOOLS
PANEL = "panel"


def dest(arm, mode):
    if (
        mode not in (TOOLS, PANEL)
        or arm not in (*ARMS, RESET)
        or (arm == RESET and mode != TOOLS)
    ):
        raise ValueError("Unknown transfer")
    return ROOT / (arm + "-" + mode + ".json")


def original():
    return BASE.marker(b.K, b.DUAL, TOOLS)


def source(arm):
    if arm not in (*ARMS, RESET):
        raise ValueError("Invalid adapter")
    return z.adapter(START if arm == RESET else arm)


def tool_config(arm, mode):
    if mode != TOOLS:
        raise ValueError("Use catalog mode")
    dest(arm, mode)
    cfg = BASE.config(BASE.key(b.K, b.DUAL), mode)
    fit = z.fitted()["files"]
    weights = cfg["adapter"] if arm == RESET else fit[arm]["adapter"]
    if (
        cfg["mode"] != "direct"
        or cfg["budget"] != 24
        or checksum(source(arm)) != weights
    ):
        raise ValueError("Changed tool deployment")
    return {
        **cfg,
        "adapter": weights,
        "fit": read(z.READY)["digest"],
        "driver": checksum(Path(__file__)),
        "role": "breadth-" + arm,
        "native_trial": checksum(Path(v.t.__file__)),
        "original": read(original())["digest"],
    }


def tool_results(arm, mode=TOOLS, file=None):
    cfg = tool_config(arm, mode)
    record = read(file or dest(arm, mode))
    scores = v.t.groups(record, cfg)
    if arm == RESET:
        previous = BASE.checked(BASE.key(b.K, b.DUAL), TOOLS)
        if scores != previous or v.t.replay(record, "direct") != v.t.replay(
            read(original()), "direct"
        ):
            raise ValueError("Dual changed on reopening")
    return scores


def catalog(arm):
    path = dest(arm, TOOLS)
    if path.exists():
        return tool_results(arm)
    BASE.checked(BASE.key(b.K, b.DUAL), TOOLS)
    v.t.evaluate(
        arm, TOOLS, b.t.a.p.paths(b.K)[0], path, source(arm), tool_config, tool_results
    )


def layout(arm, study=None):
    dest(arm, PANEL)
    study = study or f.dataset()
    tool_results(arm)
    tool_results(RESET)
    cfg, orders, ids, model, prior = ref.layout(b.K, b.DUAL, study)
    spec = tool_config(arm, TOOLS)
    adapter = source(arm)
    if prior.stat().st_size != adapter.stat().st_size:
        raise ValueError("Different adapter cost")
    for mode, (plan, _, _) in orders.items():
        if plan["model"] != spec["model"]:
            raise ValueError("Inconsistent base")
        plan.update(role="breadth-" + arm + "-" + mode, adapter=spec["adapter"])
    cfg.update(
        driver=checksum(Path(__file__)),
        reference=checksum(Path(ref.__file__)),
        fit=spec["fit"],
        catalog=read(dest(arm, TOOLS))["digest"],
        reset=read(dest(RESET, TOOLS))["digest"],
        plans={key: v[0] for key, v in orders.items()},
    )
    return cfg, orders, ids, model, adapter


def verify(setup):
    cfg, _, _, model, adapter = setup
    if cfg["driver"] != checksum(Path(__file__)) or cfg["reference"] != checksum(
        Path(ref.__file__)
    ):
        raise ValueError("Different code")
    if cfg["bytes"] != model.stat().st_size + adapter.stat().st_size:
        raise ValueError("Storage drift")
    ref.verify(({**cfg, "driver": cfg["reference"]}, *setup[1:]))


def checked(arm, study):
    inputs = layout(arm, study)
    verify(inputs)
    return inputs[0], *p.checked(b.DUAL, dest(arm, PANEL), inputs)


def collect(proc, ids, orders):
    # The last item restores the order of games when scoring completed calls.
    records = {}
    for mode in p.ORDERS:
        plan, prompts, _ = orders[mode]
        records[mode] = p.collect(proc, ids, mode, plan, prompts)
    return records


def trial(arm):
    path = dest(arm, PANEL)
    study = f.dataset()
    if path.exists():
        return checked(arm, study)
    setup = layout(arm, study)
    verify(setup)
    cfg, orders, ids, model, adapter = setup
    log = path.with_suffix(".log")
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
                raise ValueError("Launch failed")
            records = collect(proc, ids, orders)
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Comparison failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Unexpected placement")
    for entry in records.values():
        entry["buffers"] = p.budgets(text, b.DUAL, adapter=True)
        entry["checksum"] = digest(entry)
    verify(setup)
    f.c.save(path, cfg, records, lambda path: p.checked(b.DUAL, path, setup))
    print(
        "Verified broad retention",
        arm,
        "changed paths",
        sum(bool(i) for i in records[b.CHANGED]["divergence"]),
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*f.c.d.job().command[:-2], "dense_breadth.py")
    previous = original()
    for arm in (*ARMS, RESET):
        marker = dest(arm, TOOLS)
        yield Work(
            "breadth-tools-" + arm,
            marker,
            (*cmd, TOOLS, arm),
            (previous, z.READY, partial.marker(START if arm == RESET else arm)),
        )
        previous = marker
    for arm in ARMS:
        yield Work(
            "breadth-panel-" + arm,
            dest(arm, PANEL),
            (*cmd, PANEL, arm),
            (previous, dest(arm, TOOLS), ref.marker(b.K, b.DUAL), p.READY, f.TEACHER),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {TOOLS: catalog, PANEL: trial}[sys.argv[1]](sys.argv[2])
