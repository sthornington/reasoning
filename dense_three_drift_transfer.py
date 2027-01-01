"""Independent comparison of all deployed attention repairs on sealed reasoning."""

import sys
from functools import cache
from pathlib import Path

import dense_three_drift_trial as trial
import dense_three_span_transfer as source
from binding_portable import checksum
from skills_probe import digest
from width_study import read

d = trial.fit
p, t, x = source.panel, source.t, source.x
ROOT = d.ROOT / "transfer"
SCRIPT = Path(__file__)
JOINT = d.g.BASE
RESET = d.RESET
ORDER = (JOINT, d.BASE, *d.CUTS, RESET)


@cache
def inputs():
    seq = source.inputs()
    if (
        set(map(tuple, seq)) & set(map(tuple, d.g.tr.inputs()))
        or len(set(map(tuple, seq))) != p.N
    ):
        raise ValueError("Training overlap or duplicate test question")
    return seq


def marker(arm):
    if arm not in ORDER:
        raise ValueError("Unknown transfer model")
    return ROOT / (arm + ".json")


def deployment(arm):
    if arm in (JOINT, RESET):
        return d.g.before()
    return d.deployment(arm)


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "arm": arm,
        "file": deployment(arm)[1],
        "runner": x.stage().built(),
        "head": x.edit.checked()["files"][x.edit.BOTH],
        "seal": read(p.SEAL)["digest"],
        "fit": read(d.READY)["digest"],
        "inputs": digest(inputs()),
    }


def buffers(arm):
    key = JOINT if arm in (JOINT, RESET) else d.g.SELECTED
    return trial.prior.memory(
        key, marker(arm).with_suffix(".log").read_text(errors="replace")
    )


def checked(arm, file=None):
    path = marker(arm)
    doc = t.j.c.load(file or path, config(arm))
    raw = path.with_suffix(".bin")
    if (
        checksum(raw) != doc["sha"]
        or list(buffers(arm)) != doc["buffers"]
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Changed transfer output")
    answers = t.b.parse(raw.read_bytes(), p.N)
    if arm == RESET and answers[0] != checked(JOINT)[0]:
        raise ValueError("Failed transfer restoration")
    if (
        arm == JOINT
        and source.stage().marker(source.JOINT).exists()
        and answers[0] != source.checked(source.JOINT)[0]
    ):
        raise ValueError("Different Joint transfer responses")
    return answers


def run(arm):
    path = marker(arm)
    if path.is_file():
        return checked(arm)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(arm)
    seq = inputs()
    n, ref, files, _ = deployment(arm)
    verify = t.t.c.tr.r.t.a.verify
    verify(ref, files)
    vector = x.edit.path(x.edit.BOTH)
    if checksum(vector) != cfg["head"]:
        raise ValueError("Wrong command head")
    tmp, sec = t.t.execute(
        n,
        files,
        seq + [seq[i] for i in t.b.d.source.repeats(p.N)],
        x.stage().binary(t.MAIN),
        path,
        vector,
    )
    verify(ref, files)
    if checksum(vector) != cfg["head"]:
        raise ValueError("Head changed during generation")
    doc = {"sha": checksum(tmp), "seconds": sec, "buffers": list(buffers(arm))}
    tmp.replace(path.with_suffix(".bin"))
    t.j.c.save(path, cfg, doc, lambda file: checked(arm, file))
    print("Verified transfer replies", arm, len(seq), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    deps = [p.SEAL, trial.marker(RESET), x.BUILD, d.READY]
    for arm in ORDER:
        yield Work(
            "drift-transfer-" + arm,
            marker(arm),
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(marker(arm))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
