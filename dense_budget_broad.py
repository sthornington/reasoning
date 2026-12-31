"""Compare weight budgets on the paired reasoning and interactive game suite."""

import subprocess
import sys
from pathlib import Path

import dense_budget_trial as a
import dense_card_panel as panel
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, pack = a.t, a.pack
p, b, h, s = panel.p, panel.b, panel.h, panel.s
ARMS = a.ORDER[1:]


def marker(k):
    if k == pack.WIDE:
        return panel.original()
    if k not in ARMS:
        raise ValueError("Unknown deployment")
    return pack.ROOT / "reasoning" / (k + ".json")


def layout(k, study):
    source, (model, adapter) = pack.verify(k)
    cfg, orders, ids, *_ = h.ref.layout(s.WIDE, b.DUAL, study)
    for mode, (plan, _, _) in orders.items():
        plan.update(
            role=f"budget-{k}-{mode}",
            model=source["model"],
            adapter=source["adapter"],
        )
    cfg.update(
        trial=checksum(Path(__file__)),
        evaluator=checksum(Path(panel.controller.__file__)),
        export=read(a.marker(k, t.BOUND))["digest"],
        original=read(panel.original())["digest"],
        parameters=source["parameters"],
        bytes=source["bytes"],
    )
    if cfg["plans"] != {key: entry[0] for key, entry in orders.items()}:
        raise ValueError("Wrong plan")
    setup = (cfg, orders, ids, model, adapter)
    h.ref.verify(setup)
    return setup


def score(k, setup, file):
    results, data = p.checked(b.DUAL, file, setup)
    if k == pack.RESTORE:
        panel.t.replay_equal(data, read(panel.original())["data"])
    return setup[0], results, data


def checked(k, study):
    if k == pack.WIDE:
        return h.ref.checked(s.WIDE, b.DUAL, study)
    return score(k, layout(k, study), marker(k))


def run(k):
    study = h.f.dataset()
    dst = marker(k)
    if dst.is_file():
        return checked(k, study)
    dst.parent.mkdir(parents=True, exist_ok=True)
    h.ref.checked(s.WIDE, b.DUAL, study)
    a.checked(k, t.BOUND)
    setup = layout(k, study)
    cfg, orders, ids, model, adapter = setup
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(p.EXE), str(model), str(adapter)],
            env=p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            data = panel.controller.play(
                proc, {key: values[:2] for key, values in orders.items()}, ids
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong placement")
    for item in data.values():
        item["buffers"] = p.budgets(text, b.DUAL, adapter=True)
        item["checksum"] = digest(item)
    h.ref.verify(setup)
    a.c.save(dst, cfg, data, lambda file: score(k, setup, file))
    print("Verified paired reasoning and play", k, flush=True)


def jobs():
    from campaign import Work

    for k in ARMS:
        needs = [panel.original(), a.marker(k, t.BOUND)]
        if k == pack.RESTORE:
            needs.extend(marker(other) for other in ARMS[:-1])
        yield Work(
            f"budget-reasoning-{k}",
            marker(k),
            (*t.d.CMD[:-1], "dense_budget_broad.py", k),
            tuple(needs),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
