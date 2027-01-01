"""Recheck both fixed self-distillation strengths after changes to the task."""

import sys
from pathlib import Path

import dense_three_finish_trial as trial
import dense_three_transfer as panel
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, t, b, j = trial.f, trial.t, trial.b, trial.j
SCRIPT = Path(__file__)
ORDER = f.ZERO, f.PLUS, f.TWICE, f.RESET


def marker(key, arm):
    if key not in f.CUTS or arm not in ORDER:
        raise ValueError("Unrecognized depth or strength")
    return f.ROOT / ("transfer-" + key + "-" + arm + ".json")


def deployment(key, arm):
    marker(key, arm)
    return f.deployment(key, f.ZERO if arm == f.RESET else arm)


def config(key, arm):
    _, ref, _, vector = deployment(key, arm)
    return {
        "driver": checksum(SCRIPT),
        "arm": arm,
        "depth": key,
        "weights": ref,
        "runner": t.built(),
        "fit": read(f.READY)["digest"],
        "restored": read(trial.marker(key, f.RESET))["digest"],
        "parent": read(panel.stage().marker(b.RESET))["digest"],
        "vector": b.checked_files()["vectors"][vector],
        "panel": read(panel.SEAL)["digest"],
        "inputs": digest(panel.stage().ids()),
    }


def checked(key, arm, file=None):
    path = marker(key, arm)
    doc = j.c.load(file or path, config(key, arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Invalid transfer result")
    out = b.parse(raw.read_bytes(), panel.N)
    if arm == f.RESET and out[0] != checked(key, f.ZERO)[0]:
        raise ValueError("Different answers after restoring zero")
    return out


def run(key, arm):
    path = marker(key, arm)
    if path.exists():
        return checked(key, arm)
    cfg = config(key, arm)
    n, ref, files, vector = deployment(key, arm)
    seq = panel.stage().ids()
    verify = trial.c.tr.r.t.a.verify
    verify(ref, files)
    tmp, sec = t.execute(
        n,
        files,
        seq + [seq[i] for i in b.d.source.repeats(panel.N)],
        t.binary(n),
        path,
        b.vector(vector),
    )
    verify(ref, files)
    doc = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda file: checked(key, arm, file))
    print(
        "Verified transfer after stopping repair",
        key,
        arm,
        panel.N,
        round(sec, 1),
        flush=True,
    )


def jobs():
    from campaign import Work

    for key in f.CUTS:
        deps = [panel.stage().marker(b.RESET), trial.marker(key, f.RESET)]
        for arm in ORDER:
            path = marker(key, arm)
            yield Work(
                "finish-transfer-" + key + "-" + arm,
                path,
                (*j.c.d.job().command[:-2], SCRIPT.name, key, arm),
                tuple(deps),
            )
            deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
