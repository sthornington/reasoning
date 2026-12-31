"""Isolate an opening token from the continuing effects of a transferred adapter."""

import subprocess
import sys
from pathlib import Path

import dense_opening_rule as base
import dense_width_slot_trial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

n, g, ref, m = base.n, base.g, base.ref, base.m
ROOT = base.ROOT / "control"
DUAL, LOCAL = STUDENTS = (t.u.PARENT, ref.LOCAL)
TARGET, RESET = METHODS = (m.OTHER, m.RESET)


def marker(student, method):
    if student not in STUDENTS or method not in METHODS:
        raise ValueError("Unknown opening control")
    return ROOT / (student + "-" + method + ".json")


def counterpart(student):
    return (
        t.marker(t.s.WIDE, t.u.m.NEW, t.RULES)
        if student == DUAL
        else t.marker(t.s.LOCAL, t.e.FIT, t.RULES)
    )


def setup(student, method, panel):
    marker(student, method)
    cfg, views, ids, paths = ref.setup(student, panel)
    cfg.update(
        opening=n.choice(method),
        selection=read(m.DONE)["digest"],
        original=read(ref.marker(student))["digest"],
        edited=read(counterpart(student))["digest"],
        control=checksum(Path(__file__)),
        family=n.runtime(),
        runner=n.built(),
    )
    for mode, (plan, _) in views.items():
        plan.update(
            role=f"control-{student}-{method}-{mode}",
            opening=cfg["opening"],
            runner=cfg["runner"],
        )
    if cfg["views"] != {k: v[0] for k, v in views.items()}:
        raise ValueError("Plans detached")
    return cfg, views, ids, paths


def score(records, views, student, method):
    answers = ref.compare(records, views)
    if any(records[ref.b.CHANGED]["divergence"]):
        raise ValueError("Unstable paths")
    if method == RESET:
        original = read(ref.marker(student))["data"]
        for mode in n.p.ORDERS:
            if n.sequence(records[mode]) != n.sequence(original[mode]):
                raise ValueError("Original replies changed")
    return answers


def checked(student, method, panel, path=None):
    layout = setup(student, method, panel)
    ref.verify(layout)
    cfg, views, *_ = layout
    records = g.c.load(path or marker(student, method), cfg)
    return cfg, score(records, views, student, method), records


def run(student, method):
    panel = g.study()
    dest = marker(student, method)
    if dest.exists():
        return checked(student, method, panel)
    ref.checked(student, panel)
    if student == DUAL:
        t.checked(t.s.WIDE, t.u.m.NEW, t.RULES, panel)
    else:
        t.checked(t.s.LOCAL, t.e.FIT, t.RULES, panel)
    layout = setup(student, method, panel)
    ref.verify(layout)
    cfg, views, ids, paths = layout
    ROOT.mkdir(parents=True, exist_ok=True)
    log = dest.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(n.EXE), *map(str, paths), str(cfg["opening"])],
            env=n.p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            records = n.shared.play(proc, views, ids)
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Placement drift")
    for rec in records.values():
        rec["buffers"] = n.p.budgets(text, student, adapter=True)
        rec["checksum"] = digest(rec)
    ref.verify(layout)
    g.c.save(dest, cfg, records, lambda file: checked(student, method, panel, file))
    print("Verified both orders", student, method, flush=True)


def jobs():
    from campaign import Work

    cmd = (*g.c.d.job().command[:-2], "dense_rule_control.py")
    for method in METHODS:
        for student in STUDENTS:
            deps = (ref.marker(student), n.READY, m.DONE, counterpart(student))
            if method == RESET:
                deps += (marker(student, TARGET),)
            yield Work(
                "rule-control-" + student + "-" + method,
                marker(student, method),
                (*cmd, student, method),
                deps,
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
