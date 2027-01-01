"""Independent changes of one operand with unchanged and RMS-matched readouts."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_boundary_gain as gain
import dense_three_threshold_runner as runner
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

cases, prior, t, ROOT = gain.cases, gain.prior, gain.t, gain.ROOT
fit, logic = prior.fit, prior.logic
SCRIPT = Path(__file__)
CROSS, REPEAT, TOOLS = "cross", prior.NEW, prior.TOOLS
ARMS = {
    CROSS: gain.ORDER,
    REPEAT: (gain.BASE, gain.CENTER, gain.LOUD, gain.RESCALE, gain.RESET),
    TOOLS: (gain.BASE, gain.CENTER, gain.LOUD, gain.RESCALE, gain.RESET),
}


def marker(panel, arm):
    if arm not in ARMS[panel]:
        raise ValueError("Unknown model")
    if panel == TOOLS:
        return sessions().marker(arm)
    return ROOT / panel / (arm + ".json")


@cache
def requests(panel):
    if panel == CROSS:
        seq = cases.checked()
    elif panel == REPEAT:
        seq = prior.inputs(REPEAT)
    else:
        raise ValueError("Unknown panel")
    return [[0, 0, *x] for x in seq]


def spec(arm):
    original = prior.spec(gain.adapter(arm))
    scaled = gain.checked()
    head = gain.head(arm)
    sha = checksum(head)
    if sha != (original["head"] if head == prior.HEAD else scaled["sha"]):
        raise ValueError("Wrong stored readout")
    return {
        "driver": checksum(SCRIPT),
        "original": original,
        "arm": arm,
        "head": sha,
        "calibration": read(gain.READY)["digest"],
    }


def config(panel, arm):
    return {
        **spec(arm),
        "panel": panel,
        "native": runner.instrument().built(),
        "source": read(cases.READY if panel == CROSS else prior.data.READY)["digest"],
        "requests": digest(requests(panel)),
    }


def buffers(panel, arm):
    return prior.compact.prior.memory(
        prior.compact.previous.fit.g.SELECTED,
        marker(panel, arm).with_suffix(".log").read_text(errors="replace"),
    )


@cache
def checked(panel, arm, file=None):
    p = marker(panel, arm)
    doc = t.j.c.load(file or p, config(panel, arm))
    raw, trace = p.with_suffix(".bin"), p.with_suffix(".trace")
    if (
        doc["sha"] != [checksum(raw), checksum(trace)]
        or list(buffers(panel, arm)) != doc["buffers"]
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Invalid boundary results")
    seq = requests(panel)
    records, sec, rss = t.b.parse(raw.read_bytes(), len(seq))
    signals = logic.verify_trace(
        list(logic.LOG.iter_unpack(trace.read_bytes())),
        t.b.d.source.repeats(len(seq)),
        seq,
    )
    if (
        panel == REPEAT
        and arm in (gain.BASE, gain.CENTER)
        and prior.checked(REPEAT, arm)[0] != records
    ):
        raise ValueError("Observation changed a generated reply")
    source = {gain.LOUD: gain.BASE, gain.RESCALE: gain.CENTER, gain.RESET: gain.BASE}
    if arm in source:
        old, orig, *_ = checked(panel, source[arm])
        if orig != signals or (arm == gain.RESET and old != records):
            raise ValueError("Changed upstream signal or failed rollback")
    return records, signals, sec, rss


def run(panel, arm):
    p = marker(panel, arm)
    if p.exists():
        return checked(panel, arm)
    p.parent.mkdir(exist_ok=True, parents=True)
    cfg = config(panel, arm)
    seq = requests(panel)
    n, ref, files, _ = fit.deployment(gain.adapter(arm))
    head = gain.head(arm)

    def verify():
        t.t.c.tr.r.t.a.verify(ref, files)
        if ref != cfg["original"]["model"] or checksum(head) != cfg["head"]:
            raise ValueError("Wrong adapter or delivery vector")

    verify()
    tmp, sec = t.t.execute(
        n,
        files,
        seq + [seq[i] for i in t.b.d.source.repeats(len(seq))],
        runner.EXE,
        p,
        head,
    )
    verify()
    tmp.replace(p.with_suffix(".bin"))
    Path(str(tmp) + ".trace").replace(p.with_suffix(".trace"))
    doc = {
        "sha": [checksum(p.with_suffix(s)) for s in (".bin", ".trace")],
        "seconds": sec,
        "buffers": list(buffers(panel, arm)),
    }
    t.j.c.save(p, cfg, doc, lambda f: checked(panel, arm, f))
    print(
        "Verified independent decisions and layer 13 signals",
        panel,
        arm,
        len(seq),
        flush=True,
    )


@cache
def sessions():
    z = isolated(prior.earlier)
    z.ROOT, z.ORDER = ROOT / TOOLS, ARMS[TOOLS]
    z.fit = SimpleNamespace(BASE=gain.BASE, RESET=gain.RESET, path=gain.head)
    z.deployment = lambda arm: (*fit.deployment(gain.adapter(arm))[:3], arm)
    z.config = lambda arm: {
        **spec(arm),
        "source": checksum(prior.earlier.SCRIPT),
        "control": prior.earlier.config(logic.MODEL),
    }
    return z.stage()


def jobs(panel):
    from campaign import Work

    deps = [gain.READY, runner.BUILD]
    if panel == CROSS:
        deps.append(cases.READY)
    else:
        deps.append(
            prior.sessions().marker(fit.RESET)
            if panel == TOOLS
            else prior.marker(panel, fit.RESET)
        )
    for arm in ARMS[panel]:
        p = marker(panel, arm)
        yield Work(
            "reason-boundary-" + panel + "-" + arm,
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
