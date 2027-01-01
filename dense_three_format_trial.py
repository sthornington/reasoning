"""Single-request generation on code repair, plus paired structural transfer."""

import sys
from pathlib import Path

import dense_three_finish_transfer as previous
import dense_three_format as edit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

trial, c, b, j = edit.trial, edit.c, edit.b, edit.j
t = trial.t
SCRIPT = Path(__file__)
SHORT, LONG = "inspected", "transfer"


def marker(panel, arm):
    if panel not in (SHORT, LONG) or arm not in edit.ORDER:
        raise ValueError("Unknown format test")
    return edit.ROOT / (panel + "-" + arm + ".json")


def inputs(panel):
    return c.test_ids() if panel == SHORT else previous.panel.stage().ids()


def reference(panel):
    if panel == SHORT:
        return trial.marker(edit.KEY, edit.f.RESET)
    return previous.marker(edit.KEY, edit.f.RESET)


def config(panel, arm):
    _, ref, _, vector = edit.deployment(arm)
    return {
        "driver": checksum(SCRIPT),
        "arm": arm,
        "file": ref,
        "panel": panel,
        "inputs": digest(inputs(panel)),
        "fit": read(edit.READY)["digest"],
        "runner": t.built(),
        "vector": b.checked_files()["vectors"][vector],
        "prior": read(reference(panel))["digest"],
    }


def checked(panel, arm, file=None):
    path = marker(panel, arm)
    doc = j.c.load(file or path, config(panel, arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Bad word comparison")
    out = b.parse(raw.read_bytes(), len(inputs(panel)))
    if arm in (edit.BASE, edit.RESET):
        ref = trial if panel == SHORT else previous
        if out[0] != ref.checked(edit.KEY, edit.f.TWICE)[0]:
            raise ValueError("Unstable reference")
    return out


def run(panel, arm):
    path = marker(panel, arm)
    if path.exists():
        return checked(panel, arm)
    cfg = config(panel, arm)
    n, ref, files, v = edit.deployment(arm)
    verify = c.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs(panel)
    tmp, sec = t.execute(
        n,
        files,
        seq + [seq[i] for i in b.d.source.repeats(len(seq))],
        t.binary(n),
        path,
        b.vector(v),
    )
    verify(ref, files)
    doc = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda file: checked(panel, arm, file))
    print("Verified code comparison", panel, arm, len(seq), round(sec, 1), flush=True)


def jobs(panel):
    from campaign import Work

    if panel == SHORT:
        yield edit.job()
    deps = [edit.READY, reference(panel)]
    if panel == LONG:
        deps.append(marker(SHORT, edit.RESET))
    for arm in edit.ORDER:
        path = marker(panel, arm)
        yield Work(
            "format-" + panel + "-" + arm,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
