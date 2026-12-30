"""Use the frozen first-token controller for full questions, readings and game turns."""

import subprocess
import sys
from pathlib import Path

import dense_breadth as m
import dense_opening_trial as n
from binding_portable import checksum
from skills_probe import digest
from width_study import read

ROOT = n.m.ROOT / "broad"
COMMON, ALT, PARENT, REPLAY = ARMS = (
    "self-common",
    "self-alternate",
    "dual-common",
    "self-reset",
)
CONTROLS = {COMMON: n.m.FULL, ALT: n.m.OTHER, PARENT: n.m.FULL, REPLAY: n.m.RESET}
p, b = m.p, m.b


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Invalid broad controller")
    return ROOT / (arm + ".json")


def setup(arm, study):
    marker(arm)
    if arm == PARENT:
        layout = m.ref.layout(b.K, b.DUAL, study)
        baseline = m.ref.marker(b.K, b.DUAL)
    else:
        layout = m.layout(m.z.SELF, study)
        baseline = m.dest(m.z.SELF, m.PANEL)
    cfg, views, *_ = layout
    cfg.update(
        intervention=checksum(Path(__file__)),
        engine=n.built(),
        selection=read(n.m.DONE)["digest"],
        opening=n.choice(CONTROLS[arm]),
        baseline=read(baseline)["digest"],
        run=n.runtime(),
    )
    for mode, (plan, _, _) in views.items():
        plan.update(
            role=f"broader-{arm}-{mode}", opening=cfg["opening"], engine=cfg["engine"]
        )
    if cfg["plans"] != {k: v[0] for k, v in views.items()}:
        raise ValueError("Unregistered override")
    return layout


def verify(arm, layout):
    (m.ref.verify if arm == PARENT else m.verify)(layout)
    cfg = layout[0]
    if (
        cfg["intervention"] != checksum(Path(__file__))
        or cfg["engine"] != n.built()
        or cfg["run"] != n.runtime()
        or cfg["opening"] != n.choice(CONTROLS[arm])
    ):
        raise ValueError("Controller changed")


def compare(arm, path, layout):
    runs, docs = p.checked(b.DUAL, path, layout)
    if arm == REPLAY:
        original = read(m.dest(m.z.SELF, m.PANEL))["data"]
        for mode in p.ORDERS:
            before, after = original[mode], docs[mode]
            if any(before[k] != after[k] for k in ("rows", "games")) or [
                v for _, batch in before["calls"] for v in batch
            ] != [v for _, batch in after["calls"] for v in batch]:
                raise ValueError("Policy replay failed")
    return runs, docs


def checked(arm, study):
    layout = setup(arm, study)
    verify(arm, layout)
    return layout[0], *compare(arm, marker(arm), layout)


def run(arm):
    dest = marker(arm)
    study = m.f.dataset()
    if dest.exists():
        return checked(arm, study)
    layout = setup(arm, study)
    verify(arm, layout)
    cfg, views, ids, model, adapter = layout
    ROOT.mkdir(parents=True, exist_ok=True)
    log = dest.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(n.EXE), str(model), str(adapter), str(cfg["opening"])],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            if proc.stdout.readline().strip() != "READY":
                raise ValueError("Decoder not ready")
            records = m.collect(proc, ids, views)
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Incomplete comparison")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Placement drift")
    for item in records.values():
        item["buffers"] = p.budgets(text, b.DUAL, adapter=True)
        item["checksum"] = digest(item)
    verify(arm, layout)
    m.f.c.save(dest, cfg, records, lambda file: compare(arm, file, layout))
    print(
        "Verified broad opening",
        arm,
        "path changes",
        sum(map(bool, records[b.CHANGED]["divergence"])),
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*m.f.c.d.job().command[:-2], "dense_opening_broad.py")
    for arm in ARMS:
        deps = (
            n.m.DONE,
            n.READY,
            n.marker(n.m.RESET),
            m.dest(m.z.SELF, m.PANEL),
            m.ref.marker(b.K, b.DUAL),
        )
        if arm == REPLAY:
            deps += tuple(marker(a) for a in ARMS[:-1])
        yield Work("broad-opening-" + arm, marker(arm), (*cmd, arm), deps)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
