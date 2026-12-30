"""Full actions and games after writing the opening response into an existing slot."""

import subprocess
import sys
from pathlib import Path

import dense_breadth as h
import dense_start_trial as native
import dense_turn as m
from binding_portable import checksum
from skills_probe import digest
from width_study import read

v, b, p = h.v, h.b, h.p
TOOLS, PANEL = h.TOOLS, h.PANEL
RESET = "reset"
ROOT = m.ROOT / "broad"


def path(arm, mode):
    if (
        mode not in (TOOLS, PANEL)
        or arm not in (*m.ARMS, RESET)
        or arm == RESET
        and mode != TOOLS
    ):
        raise ValueError("Wrong transfer panel")
    return ROOT / (arm + "-" + mode + ".json")


def adapter(arm):
    return h.z.adapter(h.z.SELF) if arm == RESET else m.path(arm)


def config(arm, mode):
    if mode != TOOLS:
        raise ValueError("Use direct tool runner")
    path(arm, mode)
    cfg = h.tool_config(h.z.SELF, TOOLS)
    parent = cfg["adapter"]
    expected = parent if arm == RESET else m.planned()["files"][arm]["adapter"]
    if checksum(adapter(arm)) != expected or ((parent == expected) != (arm == RESET)):
        raise ValueError("Wrong file")
    return {
        **cfg,
        "role": "turn-" + arm,
        "adapter": expected,
        "selection": read(m.DONE)["digest"],
        "prefill": read(native.first_file(m))["digest"],
        "transfer": checksum(Path(__file__)),
        "self": read(h.dest(h.z.SELF, TOOLS))["digest"],
    }


def tool_results(arm, mode=TOOLS, file=None):
    doc = read(file or path(arm, mode))
    scores = v.t.groups(doc, config(arm, mode))
    if arm == RESET and (
        scores != h.tool_results(h.z.SELF)
        or v.t.replay(doc, "direct")
        != v.t.replay(read(h.dest(h.z.SELF, TOOLS)), "direct")
    ):
        raise ValueError("Changed actions on reopening")
    return scores


def catalog(arm):
    dest = path(arm, TOOLS)
    if dest.exists():
        return tool_results(arm)
    native.first_checked(study=m)
    h.tool_results(h.z.SELF)
    v.t.evaluate(
        arm, TOOLS, b.t.a.p.paths(b.K)[0], dest, adapter(arm), config, tool_results
    )


def layout(arm, study):
    path(arm, PANEL)
    tool_results(arm)
    original = h.layout(h.z.SELF, study)
    h.verify(original)
    cfg, views, ids, model, prior = original
    spec = config(arm, TOOLS)
    target = adapter(arm)
    if prior.stat().st_size != target.stat().st_size:
        raise ValueError("Unequal files")
    for mode, (plan, _, _) in views.items():
        if plan["model"] != spec["model"]:
            raise ValueError("Different base")
        plan.update(role="turn-" + arm + "-" + mode, adapter=spec["adapter"])
    cfg.update(
        plans={k: v[0] for k, v in views.items()},
        catalog=read(path(arm, TOOLS))["digest"],
        intervention=spec["transfer"],
        selection=spec["selection"],
        first=spec["prefill"],
        parent=read(h.dest(h.z.SELF, PANEL))["digest"],
    )
    return cfg, views, ids, model, target


def verify(setup):
    h.verify(setup)
    cfg, orders, *_ = setup
    if cfg["intervention"] != checksum(Path(__file__)) or any(
        v[0]["adapter"] != orders[b.FIRST][0]["adapter"] for v in orders.values()
    ):
        raise ValueError("Changed comparison")


def checked(arm, study):
    settings = layout(arm, study)
    verify(settings)
    return settings[0], *p.checked(b.DUAL, path(arm, PANEL), settings)


def trial(arm):
    study = h.f.dataset()
    dest = path(arm, PANEL)
    if dest.exists():
        return checked(arm, study)
    native.first_checked(study=m)
    setup = layout(arm, study)
    verify(setup)
    cfg, views, ids, model, weights = setup
    log = dest.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(p.EXE), str(model), str(weights)],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            if proc.stdout.readline().strip() != "READY":
                raise ValueError("Bad launch")
            records = h.collect(proc, ids, views)
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Incomplete histories")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Unexpected placement")
    for record in records.values():
        record["buffers"] = p.budgets(text, b.DUAL, adapter=True)
        record["checksum"] = digest(record)
    verify(setup)
    h.f.c.save(dest, cfg, records, lambda file: p.checked(b.DUAL, file, setup))
    print(
        "Verified broader transfer",
        arm,
        "path changes",
        sum(map(bool, records[b.CHANGED]["divergence"])),
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*h.f.c.d.job().command[:-2], "dense_turn_broad.py")
    deps = (m.DONE, native.first_file(m), h.dest(h.z.SELF, TOOLS))
    for arm in m.ARMS:
        yield Work("turn-tools-" + arm, path(arm, TOOLS), (*cmd, TOOLS, arm), deps)
    yield Work(
        "turn-tools-reset",
        path(RESET, TOOLS),
        (*cmd, TOOLS, RESET),
        (*deps, *(path(a, TOOLS) for a in m.ARMS)),
    )
    for arm in m.ARMS:
        yield Work(
            "turn-panel-" + arm,
            path(arm, PANEL),
            (*cmd, PANEL, arm),
            (*deps, path(arm, TOOLS), p.READY, h.f.TEACHER, h.dest(h.z.SELF, PANEL)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {TOOLS: catalog, PANEL: trial}[sys.argv[1]](sys.argv[2])
