"""Reload the up-row edits and answer one question at a time without paired inputs."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_offset_fit as fit
import dense_three_translate_tools as earlier
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

logic, t, data = fit.logic, fit.t, fit.data
compact = logic.compact
SCRIPT = Path(__file__)
ROOT = fit.trace.ROOT
KNOWN, NEW, TOOLS = ("earlier", data.REPEAT, "sessions")
HEAD = logic.fit.path(logic.MODEL)


def marker(panel, arm):
    if arm not in fit.ORDER or panel not in (KNOWN, NEW):
        raise ValueError("Unknown activation comparison")
    return ROOT / panel / (arm + ".json")


@cache
def inputs(panel):
    if panel == KNOWN:
        return logic.inputs()
    if panel == NEW:
        return data.checked()[NEW]
    raise ValueError("Not a reasoning panel")


def spec(arm):
    head = compact.config(logic.MODEL, compact.TRANSFER)["head"]
    if checksum(HEAD) != head:
        raise ValueError("Changed readout")
    return {
        "driver": checksum(SCRIPT),
        "model": fit.deployment(arm)[1],
        "arm": arm,
        "fit": read(fit.READY)["digest"],
        "head": head,
        "runner": compact.x.stage().built(),
    }


def config(panel, arm):
    return {
        **spec(arm),
        "panel": panel,
        "input": digest(inputs(panel)),
        "panels": read(data.READY)["digest"],
        "natural": read(logic.marker(logic.BASE))["digest"],
    }


def buffers(panel, arm):
    return compact.prior.memory(
        compact.previous.fit.g.SELECTED,
        marker(panel, arm).with_suffix(".log").read_text(errors="replace"),
    )


@cache
def checked(panel, arm, file=None):
    p = marker(panel, arm)
    doc = t.j.c.load(file or p, config(panel, arm))
    raw = p.with_suffix(".bin")
    if (
        doc["sha"] != checksum(raw)
        or list(buffers(panel, arm)) != doc["buffers"]
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Corrupt single-prompt trial")
    out = t.b.parse(raw.read_bytes(), len(inputs(panel)))
    if arm == fit.BASE and panel == KNOWN and out[0] != logic.checked(logic.BASE)[0]:
        raise ValueError("Initial outputs changed")
    if arm == fit.RESET and out[0] != checked(panel, fit.BASE)[0]:
        raise ValueError("Failed adapter restoration")
    return out


def run(panel, arm):
    p = marker(panel, arm)
    if p.is_file():
        return checked(panel, arm)
    p.parent.mkdir(parents=True, exist_ok=True)
    cfg = config(panel, arm)
    seq = inputs(panel)
    n, ref, paths, _ = fit.deployment(arm)

    def verify():
        t.t.c.tr.r.t.a.verify(ref, paths)
        if ref != cfg["model"] or checksum(HEAD) != cfg["head"]:
            raise ValueError("Wrong model or delivery vector")

    verify()
    tmp, sec = t.t.execute(
        n,
        paths,
        seq + [seq[i] for i in t.b.d.source.repeats(len(seq))],
        compact.x.stage().binary(t.MAIN),
        p,
        HEAD,
    )
    verify()
    tmp.replace(p.with_suffix(".bin"))
    doc = {
        "sha": checksum(p.with_suffix(".bin")),
        "seconds": sec,
        "buffers": list(buffers(panel, arm)),
    }
    t.j.c.save(p, cfg, doc, lambda f: checked(panel, arm, f))
    print(
        "Verified independent reasoning",
        arm,
        panel,
        len(seq),
        round(sec, 2),
        flush=True,
    )


@cache
def sessions():
    z = isolated(earlier)
    z.ROOT, z.ORDER = ROOT / TOOLS, fit.ORDER
    z.fit = SimpleNamespace(BASE=fit.BASE, RESET=fit.RESET, path=lambda arm: HEAD)
    z.deployment = lambda arm: (*fit.deployment(arm)[:3], arm)
    z.config = lambda arm: {
        **spec(arm),
        "source": checksum(earlier.SCRIPT),
        "control": earlier.config(logic.MODEL),
    }
    return z.stage()


def jobs(panel):
    from campaign import Work

    if panel not in (KNOWN, NEW, TOOLS):
        raise ValueError("Unknown offset panel")
    deps = [fit.READY, data.READY, logic.marker(logic.RESET)]
    if panel == TOOLS:
        deps.append(earlier.stage().marker(logic.fit.RESET))
    for arm in fit.ORDER:
        p = sessions().marker(arm) if panel == TOOLS else marker(panel, arm)
        yield Work(
            "reason-offset-" + panel + "-" + arm,
            p,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(p)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            sessions().run(arm)
        else:
            run(panel, arm)
