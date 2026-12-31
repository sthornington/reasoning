"""Evaluate the eight-wide files on reasoning, evidence and interactive play."""

import subprocess
import sys
from pathlib import Path

import dense_axis_trial as axis
import dense_card_engine as engine
import dense_finish_site_trial as controller
import dense_number_actions as numeric
from binding_portable import checksum
from skills_probe import digest
from width_study import read

u, t = engine.u, engine.t
h, b, p, s = t.h, t.b, t.p, t.s
ROOT = u.ROOT / "panel"
ORDER = (*u.ARMS, t.RESET)
REOPEN = "numbers-reset"
NUMERIC = (*numeric.n.METHODS, REOPEN)
AXIS_RESET = "axis-panel-reset"
AXIS = (*axis.f.RULES, AXIS_RESET)


def marker(arm):
    if arm in AXIS:
        return axis.f.ROOT / "panel" / (arm + ".json")
    if arm in NUMERIC:
        return numeric.pack.ROOT / "panel" / (arm + ".json")
    if arm not in ORDER:
        raise ValueError("Unknown panel")
    return ROOT / (arm + ".json")


def original():
    return h.ref.marker(s.WIDE, b.DUAL)


def catalog(arm):
    if arm in axis.f.RULES:
        return axis, arm
    if arm in numeric.n.METHODS:
        return numeric, arm
    return engine, u.D if arm in (t.RESET, REOPEN, AXIS_RESET) else arm


def layout(arm, study):
    runner, name = catalog(arm)
    if arm in AXIS:
        info, files = axis.f.verify(name)
        exports = axis.f.FILES
    elif arm in NUMERIC:
        info, files = numeric.pack.verify(name)
        exports = numeric.pack.FILES
    else:
        info, files = u.verify(name), u.paths(name)
        exports = u.DONE
    cfg, orders, ids, *_ = h.ref.layout(s.WIDE, b.DUAL, study)
    for mode, (plan, _, _) in orders.items():
        plan.update(
            role=f"card-union-{arm}-{mode}",
            model=info["model"],
            adapter=info["adapter"],
        )
    cfg.update(
        trial=checksum(Path(__file__)),
        evaluator=checksum(Path(controller.__file__)),
        exports=read(exports)["digest"],
        catalog=read(runner.marker(name))["digest"],
        reference=read(original())["digest"],
        parameters=info["parameters"],
        bytes=info["bytes"],
    )
    if cfg["plans"] != {mode: values[0] for mode, values in orders.items()}:
        raise ValueError("Inconsistent plans")
    setup = cfg, orders, ids, *files
    h.ref.verify(setup)
    return setup


def score(arm, setup, file):
    hits, data = p.checked(b.DUAL, file, setup)
    if arm in (t.RESET, REOPEN, AXIS_RESET):
        t.replay_equal(data, read(original())["data"])
    if arm in numeric.n.METHODS:
        owner = numeric.pack.checked()[arm]["owner"]
        if owner != arm:
            t.replay_equal(data, read(marker(owner))["data"])
    if arm in axis.f.RULES:
        owner = axis.f.checked()[arm]["owner"]
        if owner != arm:
            t.replay_equal(data, read(marker(owner))["data"])
    return setup[0], hits, data


def checked(arm, study):
    return score(arm, layout(arm, study), marker(arm))


def run(arm):
    study = h.f.dataset()
    dst = marker(arm)
    if dst.exists():
        return checked(arm, study)
    dst.parent.mkdir(parents=True, exist_ok=True)
    h.ref.checked(s.WIDE, b.DUAL, study)
    runner, name = catalog(arm)
    runner.checked(name)
    setup = layout(arm, study)
    cfg, orders, ids, model, adapter = setup
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(p.EXE), str(model), str(adapter)],
            env=p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            stderr=err,
        ) as proc,
    ):
        try:
            data = controller.play(
                proc, {key: values[:2] for key, values in orders.items()}, ids
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong placement")
    for item in data.values():
        item["buffers"] = p.budgets(text, b.DUAL, adapter=True)
        item["checksum"] = digest(item)
    h.ref.verify(setup)
    u.c.save(dst, cfg, data, lambda path: score(arm, setup, path))
    print(
        "Verified",
        arm,
        "unstable paths",
        sum(map(bool, data[b.CHANGED]["divergence"])),
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*u.m.rank.g.c.d.job().command[:-2], "dense_card_panel.py")
    for arm in ORDER:
        needs = [original(), u.DONE, engine.marker(u.D if arm == t.RESET else arm)]
        if arm == t.RESET:
            needs.extend(marker(other) for other in u.ARMS)
        yield Work("card-panel-" + arm, marker(arm), (*cmd, arm), tuple(needs))


def number_jobs():
    from campaign import Work

    cmd = (*u.m.rank.g.c.d.job().command[:-2], "dense_card_panel.py")
    for j, arm in enumerate(NUMERIC):
        runner, name = catalog(arm)
        needs = (
            original(),
            numeric.pack.FILES,
            runner.marker(name),
            *(marker(k) for k in (*u.ARMS, *NUMERIC[:j])),
        )
        yield Work("numbers-panel-" + arm, marker(arm), (*cmd, arm), needs)


def axis_jobs():
    from campaign import Work

    cmd = (*u.m.rank.g.c.d.job().command[:-2], "dense_card_panel.py")
    for j, arm in enumerate(AXIS):
        runner, name = catalog(arm)
        needs = (
            original(),
            axis.f.FILES,
            runner.marker(name),
            *(marker(k) for k in (*u.ARMS, *NUMERIC, *AXIS[:j])),
        )
        yield Work("axis-panel-" + arm, marker(arm), (*cmd, arm), needs)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
