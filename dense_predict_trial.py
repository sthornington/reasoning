"""Run the transferred weights without teacher scores or neighboring prompts."""

import math
import sys
from pathlib import Path

import dense_predict_teacher as a
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, fit, study = a.c, a.c.fit, a.study
f, p, net, tool = fit.f, fit.p, fit.net, fit.tools.old
BASE, PRIOR, RESET = f.BASE, "layer20", f.RESET
ORDER = (BASE, *fit.ARMS, PRIOR, RESET)
TOOLS = (*fit.COMBINED, tool.RESET)


def marker(k, tools=False):
    if k not in (TOOLS if tools else ORDER):
        raise ValueError("Invalid prediction trial")
    return c.ROOT / (("tool-" if tools else "scores-") + k + ".json")


def adapter(k, tools=False):
    marker(k, tools)
    if tools:
        return tool.path(k) if k == tool.RESET else fit.path(k, True)
    if k == PRIOR:
        return f.path(f.TRANSFER)
    return fit.path(k) if k in fit.ARMS else None


def panels():
    old = a.t.panels()
    return [*c.cases().values(), *(old[k] for k in (a.t.A, a.t.B, a.t.NULL))]


def rows():
    return [q for block in panels() for q in block]


def setup(k):
    file = adapter(k)
    cfg = c.checked()
    files = fit.checked()
    if k == PRIOR and checksum(file) != f.checked()["files"][f.TRANSFER]["sha256"]:
        raise ValueError("Different layer 20 baseline")
    return {
        "program": checksum(Path(__file__)),
        "key": k,
        "seal": cfg,
        "model": net.config(BASE),
        "probe": checksum(net.n.EXE),
        "adapter": files["solo"][k]["sha256"]
        if k in fit.ARMS
        else checksum(file)
        if file
        else None,
        "questions": digest([q.prompt for q in rows()]),
    }


def verified(k, file=None):
    batch = study.load(file or marker(k), setup(k))
    seq = batch["rows"]
    if (
        len(seq) != 4 * p.N + p.N // 2
        or not 0 < batch["seconds"] < 1e6
        or any(
            len(z) != len(net.a.IDS) or not all(map(math.isfinite, z))
            for _, _, z in seq
        )
    ):
        raise ValueError("Incomplete score run")
    if k in (BASE, PRIOR):
        prev = f.verified(f.TRANSFER if k == PRIOR else f.BASE)["rows"][p.N :]
        if seq[2 * p.N :] != prev:
            raise ValueError("Earlier decisions changed")
    if k != BASE:
        doc = read(marker(BASE))
        if digest(doc["data"]) != doc["digest"]:
            raise ValueError("Changed compact scores")
        old = doc["data"]["rows"]
        if [z[0] for z in seq] != [z[0] for z in old] or k == RESET and seq != old:
            raise ValueError("Different prompts or failed score replay")
    return batch


def config(k, mode):
    cfg = tool.config(tool.RESET, mode)
    if k != tool.RESET:
        cfg.update(adapter=fit.checked()["tools"][k]["sha256"])
    return dict(
        cfg,
        role="predict-tool-" + k,
        driver=checksum(Path(__file__)),
        study=read(fit.DONE)["digest"],
    )


def checked(k, mode="tools", file=None):
    doc = read(file or marker(k, True))
    results = tool.trial.groups(doc, config(k, mode))
    if k == tool.RESET and tool.trial.replay(doc, "direct") != tool.trial.replay(
        read(tool.REFERENCE), "direct"
    ):
        raise ValueError("Different tool actions after rollback")
    return results


def run(k, kind):
    if kind not in ("tools", "scores"):
        raise ValueError("Invalid trial")
    tools = kind == "tools"
    dest = marker(k, tools)
    if dest.exists():
        return (checked if tools else verified)(k)
    if tools:
        tool.trial.evaluate(
            k, "tools", net.n.MODEL, dest, adapter(k, True), config, checked
        )
    else:
        cfg = setup(k)
        batch = p.execute(rows(), adapter(k), False, dest)
        study.save(dest, cfg, batch, lambda tmp: verified(k, tmp))
        print("Verified individual decisions", k, len(batch["rows"]), flush=True)


def jobs():
    from campaign import Work

    yield fit.m.job()
    yield fit.job()
    yield c.job()
    yield a.job()
    prev = c.SEAL
    for kind, order in (("scores", ORDER), ("tools", TOOLS)):
        for k in order:
            dest = marker(k, kind == "tools")
            yield Work(
                "predict-" + kind + "-" + k,
                dest,
                (*net.n.job().command[:-1], "dense_predict_trial.py", k, kind),
                (prev, fit.DONE),
            )
            prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
