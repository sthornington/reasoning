"""Evaluate mixed-width Dual on autonomous questions, games and catalog actions."""

import subprocess
import sys
from pathlib import Path

import dense_fork_pack as pack
import dense_width_slot_trial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

rank, c, s = pack.rank, pack.c, pack.s
p, h, v, b = t.p, t.h, t.v, t.b
TOOLS, BROAD, RESET = t.TOOLS, t.BROAD, t.RESET
ORDER = (*rank.MIXED, rank.SLICED, RESET)
ROOT = pack.ROOT / "evaluation"


def marker(arm, task):
    if arm not in ORDER or task not in (TOOLS, BROAD):
        raise ValueError("Unknown deployment or panel")
    return ROOT / (arm + "-" + task + ".json")


def paths(arm):
    return s.files(s.WIDE)[0] if arm == RESET else pack.paths(arm)


def spec(arm):
    if arm == RESET:
        s.verify(s.WIDE)
        return {
            **s.files(s.WIDE)[1],
            "parameters": pack.BASE_PARAMS,
            "bytes": pack.BASE_BYTES,
        }
    return pack.verify(arm)


def baseline():
    return t.original(s.WIDE)


def catalog(arm):
    original = h.BASE.config(h.BASE.key(s.WIDE, b.DUAL), TOOLS)
    info = spec(arm)
    if (
        original["budget"] != 24
        or original["mode"] != "direct"
        or original["model"] != s.files(s.WIDE)[1]["model"]
    ):
        raise ValueError("Changed tool comparison")
    return {
        **original,
        "model": info["model"],
        "adapter": info["adapter"],
        "role": "fork-width-" + arm,
        "exports": read(pack.DONE)["digest"],
        "reference": read(baseline())["digest"],
        "trial": checksum(Path(__file__)),
        "evaluator": checksum(Path(v.t.__file__)),
    }


def tools(arm, file=None):
    doc = read(file or marker(arm, TOOLS))
    hits = v.t.groups(doc, catalog(arm))
    if arm == RESET and v.t.replay(doc, "direct") != v.t.replay(
        read(baseline()), "direct"
    ):
        raise ValueError("Catalog rollback changed actions")
    return hits


def layout(arm, study):
    tools(arm)
    info = spec(arm)
    cfg, orders, ids, *_ = h.ref.layout(s.WIDE, b.DUAL, study)
    for mode, (plan, _, _) in orders.items():
        plan.update(
            role="fork-width-" + arm + "-" + mode,
            model=info["model"],
            adapter=info["adapter"],
        )
    cfg.update(
        bytes=info["bytes"],
        parameters=info["parameters"],
        trial=checksum(Path(__file__)),
        catalog=read(marker(arm, TOOLS))["digest"],
        exports=read(pack.DONE)["digest"],
        original=read(h.ref.marker(s.WIDE, b.DUAL))["digest"],
    )
    if cfg["plans"] != {mode: x[0] for mode, x in orders.items()}:
        raise ValueError("Detached plans")
    setup = (cfg, orders, ids, *paths(arm))
    h.ref.verify(setup)
    return setup


def replay_equal(records, prior):
    for mode in p.ORDERS:
        if v.t.replay(records[mode], "reserve") != v.t.replay(prior[mode], "reserve"):
            raise ValueError("Reopened parent changed a response")
    if records[b.CHANGED]["divergence"] != prior[b.CHANGED]["divergence"]:
        raise ValueError("Reopened parent changed path consistency")


def scores(arm, setup, file):
    results, records = p.checked(b.DUAL, file, setup)
    if arm == RESET:
        replay_equal(records, read(h.ref.marker(s.WIDE, b.DUAL))["data"])
    return setup[0], results, records


def checked(arm, study):
    return scores(arm, layout(arm, study), marker(arm, BROAD))


def run(arm, task):
    target = marker(arm, task)
    target.parent.mkdir(exist_ok=True, parents=True)
    if task == TOOLS:
        if target.exists():
            return tools(arm)
        h.BASE.checked(h.BASE.key(s.WIDE, b.DUAL), TOOLS)
        model, adapter = paths(arm)
        return v.t.evaluate(
            arm,
            task,
            model,
            target,
            adapter,
            lambda a, _: catalog(a),
            lambda a, _, file: tools(a, file),
        )
    study = h.f.dataset()
    if target.exists():
        return checked(arm, study)
    h.ref.checked(s.WIDE, b.DUAL, study)
    setup = layout(arm, study)
    cfg, orders, ids, model, adapter = setup
    log = target.with_suffix(".log")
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
                raise ValueError("Missing native startup")
            data = {
                mode: p.collect(proc, ids, mode, *orders[mode][:2]) for mode in p.ORDERS
            }
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Native replay incomplete")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Incomplete placement")
    for rec in data.values():
        rec["buffers"] = p.budgets(text, b.DUAL, adapter=True)
        rec["checksum"] = digest(rec)
    h.ref.verify(setup)
    c.save(target, cfg, data, lambda path: scores(arm, setup, path))
    print(
        "Verified",
        arm,
        "unstable answers",
        sum(map(bool, data[b.CHANGED]["divergence"])),
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*rank.g.c.d.job().command[:-2], "dense_fork_trial.py")
    yield from rank.jobs()
    yield pack.job()
    for task in (TOOLS, BROAD):
        for arm in ORDER:
            needs = [pack.DONE, baseline()]
            if task == BROAD:
                needs.extend(
                    [
                        marker(arm, TOOLS),
                        marker(RESET, TOOLS),
                        h.ref.marker(s.WIDE, b.DUAL),
                    ]
                )
            if arm == RESET:
                needs.extend(marker(k, task) for k in rank.ARMS)
            yield Work(
                "fork-width-" + task + "-" + arm,
                marker(arm, task),
                (*cmd, arm, task),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
