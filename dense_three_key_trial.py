"""Deploy the one-row corrections with autonomous calls and record-choice controls."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_binding_trial as paired
import dense_three_key_fit as fit
import dense_three_translate_tools as older
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
probe = fit.probe
x, t = probe.x, probe.t
ROOT = fit.ROOT
EXEC = (fit.BASE, fit.PAIR, fit.PLAIN, fit.WRONG, fit.RESET)
N = 2 * paired.d.EXAM + 384
TOOLS, DIRECT = "sessions", "records"


def marker(arm):
    if arm not in fit.ORDER:
        raise ValueError("Invalid key trial")
    return ROOT / DIRECT / (arm + ".json")


@cache
def inputs():
    panel = paired.inputs()[: 2 * paired.d.EXAM] + paired.inputs()[-384:]
    if (
        len(panel) != N
        or len(set(map(tuple, panel))) != N
        or set(map(tuple, panel)) & set(map(tuple, fit.trace.inputs()))
    ):
        raise ValueError("Unexpected record trial")
    return panel


def spec(arm):
    if arm not in fit.ORDER:
        raise ValueError("Unknown transfer")
    files = fit.checked()["files"]
    return {
        "driver": checksum(SCRIPT),
        "arm": arm,
        "fit": read(fit.READY)["digest"],
        "model": probe.trial.deployment()[1],
        "key": files.get(arm, fit.config()["parent"]),
    }


def config(arm):
    return {
        **spec(arm),
        "base": read(probe.trial.old.marker(probe.parent.BOTH))["digest"],
        "runner": paired.stage().built(),
        "source": checksum(paired.SCRIPT),
        "input": digest(inputs()),
    }


def session_config(arm):
    return {
        **spec(arm),
        "earlier": older.config(probe.parent.BOTH),
        "source": checksum(older.SCRIPT),
        "restore": read(older.stage().marker(probe.parent.RESET))["digest"],
    }


@cache
def sessions():
    z = isolated(older)
    z.ROOT = ROOT / TOOLS
    z.ORDER, z.fit = EXEC, fit
    z.trial = SimpleNamespace(deployment=probe.trial.deployment)
    z.config = session_config
    return z.stage()


def buffers(arm):
    return probe.trial.prior.memory(
        probe.trial.old.previous.fit.g.SELECTED,
        marker(arm).with_suffix(".log").read_text(errors="replace"),
    )


def checked(arm, file=None):
    p = marker(arm)
    doc = t.j.c.load(file or p, config(arm))
    raw, trace = p.with_suffix(".bin"), p.with_suffix(".map")
    if (
        doc["files"] != [checksum(raw), checksum(trace)]
        or not 0 < doc["seconds"] < 7200
        or list(buffers(arm)) != doc["buffers"]
    ):
        raise ValueError("Changed output or deployment cost")
    items, sec, rss = t.b.parse(raw.read_bytes(), N)
    traces = paired.parse_trace(
        trace.read_bytes(), items, inputs(), t.b.d.source.repeats(N)
    )
    if (
        arm == fit.BASE
        and items[-384:] != probe.trial.old.checked(probe.parent.BOTH)[0][-384:]
    ):
        raise ValueError("Changed reasoning control")
    if arm == fit.RESET and (items, traces) != checked(fit.BASE)[:2]:
        raise ValueError("Restoring original selector changed replies or records")
    return items, traces, sec, rss


def run(arm):
    p = marker(arm)
    if p.is_file():
        return checked(arm)
    p.parent.mkdir(parents=True, exist_ok=True)
    cfg = config(arm)
    n, ref, paths, _ = probe.trial.deployment()

    def verify():
        t.t.c.tr.r.t.a.verify(ref, paths)
        if checksum(fit.path(arm)) != cfg["key"]:
            raise ValueError("Incorrect projection")

    seq = inputs()
    verify()
    tmp, sec = t.t.execute(
        n,
        paths,
        seq + [seq[i] for i in t.b.d.source.repeats(N)],
        paired.stage().binary(t.MAIN),
        p,
        fit.path(arm),
    )
    verify()
    trace = Path(str(tmp) + ".map")
    doc = {
        "files": [checksum(tmp), checksum(trace)],
        "seconds": sec,
        "buffers": list(buffers(arm)),
    }
    trace.replace(p.with_suffix(".map"))
    tmp.replace(p.with_suffix(".bin"))
    t.j.c.save(p, cfg, doc, lambda file: checked(arm, file))
    print("Verified compact selector", arm, N, round(sec, 2), flush=True)


def jobs(panel):
    from campaign import Work

    deps = [fit.READY, paired.BUILD, older.stage().marker(probe.parent.RESET)]
    for arm in EXEC:
        p = sessions().marker(arm) if panel == TOOLS else marker(arm)
        yield Work(
            "key-" + panel + "-" + arm,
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
            (ROOT / TOOLS).mkdir(parents=True, exist_ok=True)
            sessions().run(arm)
        elif panel == DIRECT:
            run(arm)
        else:
            raise ValueError("Unknown panel")
