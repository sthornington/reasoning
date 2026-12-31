"""Compare verdict writes on the paired reasoning and interactive game suite."""

import subprocess
import sys
from pathlib import Path

import dense_basis_trial as a
import dense_card_panel as panel
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, v, d = a.t, a.v, a.d
p, b, h, s = panel.p, panel.b, panel.h, panel.s
FREE, PAD, LONG, DROP, WRONG, REOPEN = ARMS = (
    v.f.FREE,
    v.f.PAD,
    v.LONG,
    v.DROP,
    v.WRONG,
    v.RESET,
)


def marker(k, arm):
    if k not in d.FILES or arm not in ARMS:
        raise ValueError("Unknown deployment")
    return d.ROOT / "broad" / k / (arm + ".json")


def prior(k):
    return panel.marker(d.UNION) if k == d.UNION else h.ref.marker(s.LOCAL, b.DUAL)


def baseline(k, study):
    if k == d.UNION:
        return panel.checked(k, study)
    return h.ref.checked(s.LOCAL, b.DUAL, study)


def runner(arm):
    return t if arm in (FREE, PAD) else a


def layout(k, arm, study):
    marker(k, arm)
    control = read(prior(k))
    original = read(d.marker(k))["config"]
    if any(
        plan[key] != original[key]
        for plan in control["config"]["plans"].values()
        for key in ("model", "adapter")
    ):
        raise ValueError("Wrong original")
    impl = runner(arm)
    source, (model, adapter) = impl.layout(k, arm, t.BOUND)
    cfg, orders, ids, *_ = h.ref.layout(s.WIDE, b.DUAL, study)
    for mode, (plan, _, _) in orders.items():
        plan.update(
            role=f"verdict-{k}-{arm}-{mode}",
            model=source["model"],
            adapter=source["adapter"],
        )
    cfg.update(
        trial=checksum(Path(__file__)),
        evaluator=checksum(Path(panel.controller.__file__)),
        export=read(impl.marker(k, arm, t.BOUND))["digest"],
        original=control["digest"],
        parameters=source["parameters"],
        bytes=source["bytes"],
    )
    if cfg["plans"] != {key: entry[0] for key, entry in orders.items()}:
        raise ValueError("Wrong plan")
    setup = (cfg, orders, ids, model, adapter)
    h.ref.verify(setup)
    return setup


def score(k, arm, setup, file):
    results, data = p.checked(b.DUAL, file, setup)
    if arm == REOPEN:
        panel.t.replay_equal(data, read(prior(k))["data"])
    return setup[0], results, data


def checked(k, arm, study):
    return score(k, arm, layout(k, arm, study), marker(k, arm))


def run(k, arm):
    study = h.f.dataset()
    dst = marker(k, arm)
    if dst.is_file():
        return checked(k, arm, study)
    dst.parent.mkdir(parents=True, exist_ok=True)
    baseline(k, study)
    runner(arm).checked(k, arm, t.BOUND)
    setup = layout(k, arm, study)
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
    a.c.save(dst, cfg, data, lambda file: score(k, arm, setup, file))
    print("Verified paired reasoning and play", k, arm, flush=True)


def jobs():
    from campaign import Work

    for arm in (LONG, FREE, WRONG, DROP, PAD, REOPEN):
        for k in d.FILES:
            needs = [prior(k), runner(arm).marker(k, arm, t.BOUND)]
            if arm == REOPEN:
                needs.extend(marker(k, key) for key in ARMS[:-1])
            yield Work(
                f"verdict-reasoning-{k}-{arm}",
                marker(k, arm),
                (*d.CMD[:-1], "dense_verdict_broad.py", k, arm),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
