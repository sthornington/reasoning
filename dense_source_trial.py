"""Check the new GGUF files with closed-loop catalogs and autonomous reasoning."""

import subprocess
import sys
from pathlib import Path

import dense_finish_site_trial as controller
import dense_source_pack as pack
from binding_portable import checksum
from skills_probe import digest
from width_study import read

m = pack.m
t = m.cases.trial
s, c, p, h, b = t.s, t.c, t.p, t.h, t.b
TOOLS, BROAD, RESET = t.TOOLS, t.BROAD, t.RESET
ORDER = (*m.ARMS, RESET)
ROOT = pack.ROOT / "decisions"


def marker(arm, task):
    if arm not in ORDER or task not in (TOOLS, BROAD):
        raise ValueError("Unknown decision comparison")
    return ROOT / (arm + "-" + task + ".json")


def name(arm):
    return pack.BASE if arm == RESET else arm


def base(task):
    return t.marker(pack.BASE, task)


def context(arm, task):
    info = pack.verify(name(arm))
    return {
        "trial": checksum(Path(__file__)),
        "bytes": info["bytes"],
        "parameters": info["parameters"],
        "model": info["model"],
        "adapter": info["adapter"],
        "evaluation": checksum(Path(t.__file__)),
        "placements": read(pack.DONE)["digest"],
        "contrast": read(base(task))["digest"],
    }


def catalog(arm):
    cfg = t.catalog(pack.BASE)
    cfg.update(context(arm, TOOLS), role="source-swap-" + arm)
    return cfg


def tools(arm, file=None):
    doc = read(file or marker(arm, TOOLS))
    hits = t.v.t.groups(doc, catalog(arm))
    if arm == RESET and t.v.t.replay(doc, "direct") != t.v.t.replay(
        read(base(TOOLS)), "direct"
    ):
        raise ValueError("Contrast did not replay")
    return hits


def setup(arm, study):
    tools(arm)
    cfg, orders, ids, *_ = h.ref.layout(s.WIDE, b.DUAL, study)
    cfg.update(context(arm, BROAD), catalog=read(marker(arm, TOOLS))["digest"])
    for mode, (plan, _, _) in orders.items():
        plan.update(
            role=f"source-swap-{arm}-{mode}", model=cfg["model"], adapter=cfg["adapter"]
        )
    if cfg["plans"] != {mode: data[0] for mode, data in orders.items()}:
        raise ValueError("Inconsistent orders")
    result = cfg, orders, ids, *pack.paths(name(arm))
    h.ref.verify(result)
    return result


def score(arm, layout, file):
    hits, doc = p.checked(b.DUAL, file, layout)
    if arm == RESET:
        t.replay_equal(doc, read(base(BROAD))["data"])
    return layout[0], hits, doc


def checked(arm, study):
    return score(arm, setup(arm, study), marker(arm, BROAD))


def run(arm, task):
    path = marker(arm, task)
    ROOT.mkdir(parents=True, exist_ok=True)
    if task == TOOLS:
        if path.exists():
            return tools(arm)
        t.tools(pack.BASE)
        model, adapter = pack.paths(name(arm))
        return t.v.t.evaluate(
            arm,
            task,
            model,
            path,
            adapter,
            lambda a, _: catalog(a),
            lambda a, _, file: tools(a, file),
        )
    study = h.f.dataset()
    if path.exists():
        return checked(arm, study)
    t.checked(pack.BASE, study)
    layout = setup(arm, study)
    cfg, orders, ids, model, adapter = layout
    log = path.with_suffix(".log")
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
            doc = controller.play(
                proc, {key: values[:2] for key, values in orders.items()}, ids
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Unexpected placement")
    for rec in doc.values():
        rec["buffers"] = p.budgets(text, b.DUAL, adapter=True)
        rec["checksum"] = digest(rec)
    h.ref.verify(layout)
    c.save(path, cfg, doc, lambda q: score(arm, layout, q))
    print(
        "Verified whole decisions",
        arm,
        "changed paths",
        sum(map(bool, doc[b.CHANGED]["divergence"])),
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*m.rank.g.c.d.job().command[:-2], "dense_source_trial.py")
    for task in (TOOLS, BROAD):
        for arm in ORDER:
            needs = [base(task), pack.DONE]
            if task == BROAD:
                needs.extend([marker(arm, TOOLS), marker(RESET, TOOLS)])
            if arm == RESET:
                needs.extend(marker(other, task) for other in m.ARMS)
            yield Work(
                f"source-{task}-{arm}",
                marker(arm, task),
                (*cmd, arm, task),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
