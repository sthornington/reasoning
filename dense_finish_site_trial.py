"""Use the original native decoder to check the four saved single-block edits."""

import subprocess
import sys
from pathlib import Path

import dense_finish_site as m
import dense_partial_trial as old
from binding_portable import checksum
from skills_probe import digest
from width_study import read

z, p, t = m.z, old.p, old.t
RANKS = ("selected", "control")


def marker(rank, recipient):
    if rank not in RANKS or recipient not in m.FILES:
        raise ValueError("Invalid treatment")
    return m.ROOT / f"native-{rank}-{recipient}.json"


def layout(rank, recipient, panel):
    marker(rank, recipient)
    record = m.checked()[RANKS.index(rank)]
    site = record["site"]
    target = m.file(site, recipient)
    cfg, views, ids, (base, adapter) = old.setup(recipient, panel)
    if target.stat().st_size != adapter.stat().st_size:
        raise ValueError("Unequal file sizes")
    expected = record["weights"][recipient]
    if expected == cfg["adapter"]:
        raise ValueError("Weight exchange had no effect")
    cfg.update(
        intervention=checksum(Path(__file__)),
        edit=read(m.DONE)["digest"],
        original=read(old.marker(recipient))["digest"],
        recipient=recipient,
        rank=rank,
        site=site,
        adapter=expected,
    )
    for mode, (plan, _) in views.items():
        plan.update(role=f"block-{rank}-{recipient}-{mode}", adapter=expected)
    if cfg["plans"] != {k: v[0] for k, v in views.items()}:
        raise ValueError("Inconsistent plans")
    return cfg, views, ids, (base, target)


def checked(rank, recipient, panel):
    setup = layout(rank, recipient, panel)
    old.verify(setup)
    cfg, views, *_ = setup
    data = t.c.load(marker(rank, recipient), cfg)
    return cfg, old.check_orders(data, views), data


def play(proc, views, ids):
    if proc.stdout.readline().strip() != "READY":
        raise ValueError("Decoder not ready")
    records = {}
    for mode in p.ORDERS:
        plan, inputs = views[mode]
        records[mode] = p.collect(proc, ids, mode, plan, inputs)
    proc.stdin.close()
    if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
        raise ValueError("Incomplete trajectory comparison")
    return records


def run(rank, recipient):
    path = marker(rank, recipient)
    panel = t.study()
    if path.exists():
        return checked(rank, recipient, panel)
    old.checked(recipient, panel)
    setup = layout(rank, recipient, panel)
    old.verify(setup)
    cfg, views, ids, paths = setup
    log = path.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(p.EXE), *map(str, paths)],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            data = play(proc, views, ids)
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong device")
    for doc in data.values():
        doc["buffers"] = p.budgets(text, recipient, adapter=True)
        doc["checksum"] = digest(doc)
    old.verify(setup)
    t.c.save(
        path, cfg, data, lambda target: old.check_orders(t.c.load(target, cfg), views)
    )
    print(
        "Verified block",
        cfg["site"],
        recipient,
        "path changes",
        sum(map(bool, data[old.b.CHANGED]["divergence"])),
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*t.c.d.job().command[:-2], "dense_finish_site_trial.py")
    for recipient in reversed(m.FILES):
        for rank in RANKS:
            yield Work(
                f"finish-native-{recipient}-{rank}",
                marker(rank, recipient),
                (*cmd, rank, recipient),
                (m.DONE, p.READY, old.marker(recipient), t.TEACHER),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
