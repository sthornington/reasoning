"""Free decoding after folding out training topic shifts. No interventions at inference."""

import sys
from functools import cache
from pathlib import Path

import dense_three_topic_fit as fit
import dense_three_translate_tools as original_tools
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
data = fit.data
old = data.previous
t, x, prior = old.t, old.x, old.prior
DIRECT, TRANSFER, WIND = old.DIRECT, old.TRANSFER, data.WIND
JOINT = fit.tr.BASE
COMPARE = (fit.BASE, fit.PAIR, fit.RESET)
ORDERS = {DIRECT: fit.ORDER, WIND: (JOINT, *fit.ORDER), TRANSFER: COMPARE}


def marker(arm, panel=DIRECT):
    if panel not in ORDERS or arm not in ORDERS[panel]:
        raise ValueError("Unknown condition")
    if arm == fit.BASE and panel != WIND:
        return old.marker(fit.parent.BOTH, panel)
    return fit.ROOT / panel / (arm + ".json")


def deployment(arm=fit.BASE):
    return fit.tr.gate.deployment(JOINT) if arm == JOINT else old.deployment()


def vector(arm):
    return fit.parent.original() if arm == JOINT else fit.path(arm)


@cache
def inputs(panel):
    if panel == WIND:
        return [a for a, _ in data.checked()[WIND]]
    return old.inputs(panel)


def config(arm, panel=DIRECT):
    marker(arm, panel)
    edited = fit.checked()["files"]
    head = (
        fit.parent.e.checked()["files"][fit.parent.e.BOTH]
        if arm == JOINT
        else edited.get(arm, fit.config()["parent"])
    )
    return {
        "driver": checksum(SCRIPT),
        "panel": panel,
        "arm": arm,
        "file": deployment(arm)[1],
        "runner": x.stage().built(),
        "input": digest(inputs(panel)),
        "fit": read(fit.READY)["digest"],
        "cases": read(data.READY)["digest"],
        "head": head,
        "source": read(marker(fit.BASE))["digest"],
        "runner_script": checksum(old.SCRIPT),
    }


def buffers(arm, panel=DIRECT):
    key = JOINT if arm == JOINT else old.previous.fit.g.SELECTED
    return prior.memory(
        key, marker(arm, panel).with_suffix(".log").read_text(errors="replace")
    )


def checked(arm, file=None, panel=DIRECT):
    dest = marker(arm, panel)
    if panel != WIND and arm == fit.BASE:
        return old.checked(fit.parent.BOTH, file, panel)
    doc = t.j.c.load(file or dest, config(arm, panel))
    raw = dest.with_suffix(".bin")
    if (
        checksum(raw) != doc["sha"]
        or not 0 < doc["seconds"] < 7200
        or list(buffers(arm, panel)) != doc["buffers"]
    ):
        raise ValueError("Generated replies or memory changed")
    result = t.b.parse(raw.read_bytes(), len(inputs(panel)))
    if arm == fit.RESET and result[0] != checked(fit.BASE, panel=panel)[0]:
        raise ValueError("Restoring translated readout changed responses")
    return result


def run(arm, panel):
    dest = marker(arm, panel)
    if dest.is_file():
        return checked(arm, panel=panel)
    if panel != WIND and arm == fit.BASE:
        raise ValueError("Missing reference")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cfg = config(arm, panel)
    n, ref, files, _ = deployment(arm)
    seq = inputs(panel)
    head = vector(arm)

    def verify():
        t.t.c.tr.r.t.a.verify(ref, files)
        if checksum(head) != cfg["head"]:
            raise ValueError("Wrong topic file")

    verify()
    tmp, elapsed = t.t.execute(
        n,
        files,
        seq + [seq[i] for i in t.b.d.source.repeats(len(seq))],
        x.stage().binary(t.MAIN),
        dest,
        head,
    )
    verify()
    doc = {
        "sha": checksum(tmp),
        "seconds": elapsed,
        "buffers": list(buffers(arm, panel)),
    }
    tmp.replace(dest.with_suffix(".bin"))
    t.j.c.save(dest, cfg, doc, lambda f: checked(arm, f, panel))
    print("Verified topic replies", panel, arm, len(seq), round(elapsed, 2), flush=True)


@cache
def sessions():
    runner = isolated(original_tools)
    runner.ROOT = fit.ROOT / "sessions"
    runner.SCRIPT = SCRIPT
    runner.ORDER, runner.fit = COMPARE, fit
    runner.trial = sys.modules[__name__]
    base = runner.config
    runner.config = lambda arm: {**base(arm), "source": checksum(original_tools.SCRIPT)}
    return runner.stage()


def jobs(panel):
    from campaign import Work

    deps = [fit.READY, data.READY, old.marker(fit.parent.RESET), x.BUILD]
    evidence = panel == "sessions"
    if evidence:
        deps.extend(
            [marker(fit.RESET), original_tools.stage().marker(fit.parent.RESET)]
        )
    elif panel == TRANSFER:
        deps.extend([marker(fit.RESET), old.marker(fit.parent.RESET, panel)])
    for arm in COMPARE if evidence else ORDERS[panel]:
        if arm == fit.BASE and panel in (DIRECT, TRANSFER):
            continue
        path = sessions().marker(arm) if evidence else marker(arm, panel)
        yield Work(
            "topic-" + panel + "-" + arm,
            path,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == "sessions":
            (fit.ROOT / "sessions").mkdir(parents=True, exist_ok=True)
            sessions().run(arm)
        else:
            run(arm, panel)
