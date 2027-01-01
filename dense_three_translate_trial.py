"""Measure real replies from the compact file with a translated command head."""

import sys
from pathlib import Path

import dense_three_drift_transfer as fresh
import dense_three_translate as fit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
x, t = fit.x, fit.t
previous = fit.trace.gate.trial
prior = previous.prior
DIRECT, TRANSFER = "direct", "transfer"
COMPARE = (fit.BASE, fit.BOTH, fit.RESET)
ORDERS = {
    DIRECT: (fit.BASE, fit.BOTH, fit.GATE, fit.CHOICE, fit.WRONG, fit.RESET),
    TRANSFER: COMPARE,
}


def marker(arm, panel=DIRECT):
    if panel not in ORDERS or arm not in ORDERS[panel]:
        raise ValueError("Unknown panel or weight edit")
    if panel == DIRECT and arm == fit.BASE:
        return previous.marker(fit.BASE)
    return fit.ROOT / panel / (arm + ".json")


def deployment():
    return fit.trace.gate.deployment(fit.trace.CUT)


def inputs(panel):
    if panel == DIRECT:
        return x.inputs()
    if panel == TRANSFER:
        return fresh.inputs()
    raise ValueError("Unknown panel")


def config(arm, panel=DIRECT):
    marker(arm, panel)
    files = fit.checked()["files"]
    return {
        "driver": checksum(SCRIPT),
        "panel": panel,
        "arm": arm,
        "file": deployment()[1],
        "runner": x.stage().built(),
        "head": files.get(arm, fit.e.checked()["files"][fit.e.BOTH]),
        "fit": read(fit.READY)["digest"],
        "reference": read(marker(fit.BASE))["digest"],
        "seal": read(fresh.p.SEAL)["digest"],
        "inputs": digest(inputs(panel)),
    }


def buffers(arm, panel=DIRECT):
    return prior.memory(
        previous.fit.g.SELECTED,
        marker(arm, panel).with_suffix(".log").read_text(errors="replace"),
    )


def checked(arm, file=None, panel=DIRECT):
    path = marker(arm, panel)
    if panel == DIRECT and arm == fit.BASE:
        return previous.checked(arm, file)
    doc = t.j.c.load(file or path, config(arm, panel))
    raw = path.with_suffix(".bin")
    if (
        checksum(raw) != doc["sha"]
        or list(buffers(arm, panel)) != doc["buffers"]
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Command output or runtime changed")
    answers = t.b.parse(raw.read_bytes(), len(inputs(panel)))
    if arm == fit.RESET and answers[0] != checked(fit.BASE, panel=panel)[0]:
        raise ValueError("Head rollback changed replies")
    if (
        panel == TRANSFER
        and arm == fit.BASE
        and fresh.marker(fresh.d.BASE).exists()
        and answers[0] != fresh.checked(fresh.d.BASE)[0]
    ):
        raise ValueError("Transfer control changed")
    return answers


def run(arm, panel):
    path = marker(arm, panel)
    if path.is_file():
        return checked(arm, panel=panel)
    if panel == DIRECT and arm == fit.BASE:
        raise ValueError("Missing prior compact file run")
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = config(arm, panel)
    seq = inputs(panel)
    n, ref, files, _ = deployment()
    verify = t.t.c.tr.r.t.a.verify
    vector = fit.path(arm)
    verify(ref, files)
    if checksum(vector) != cfg["head"]:
        raise ValueError("Incorrect head")
    tmp, sec = t.t.execute(
        n,
        files,
        seq + [seq[i] for i in t.b.d.source.repeats(len(seq))],
        x.stage().binary(t.MAIN),
        path,
        vector,
    )
    verify(ref, files)
    if checksum(vector) != cfg["head"]:
        raise ValueError("Head changed while decoding")
    doc = {"sha": checksum(tmp), "seconds": sec, "buffers": list(buffers(arm, panel))}
    tmp.replace(path.with_suffix(".bin"))
    t.j.c.save(path, cfg, doc, lambda f: checked(arm, f, panel))
    print(
        "Verified translated replies", arm, panel, len(seq), round(sec, 2), flush=True
    )


def jobs(panel):
    from campaign import Work

    deps = [fit.READY, marker(fit.BASE), fresh.p.SEAL, x.BUILD]
    if panel == TRANSFER:
        deps.append(marker(fit.RESET))
    for arm in ORDERS[panel]:
        if panel == DIRECT and arm == fit.BASE:
            continue
        path = marker(arm, panel)
        yield Work(
            "translate-" + panel + "-" + arm,
            path,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[2], sys.argv[1])
