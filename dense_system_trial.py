"""Autonomous matched trials with self or wider system caches on development only."""

import subprocess
import sys
from pathlib import Path

import dense_system_probe as d
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s = d.s
p, b, live = s.p, s.b, s.live
ROOT = s.ROOT / "trials"
STUDIES = tuple((k, mode) for k in s.LAYOUTS[1:] for mode in (s.SELF, s.DONOR))


def marker(k, mode):
    if (k, mode) not in STUDIES:
        raise ValueError("Unregistered comparison")
    return ROOT / (k + "-" + mode + ".json")


def panels(k, mode, panel, native):
    (qs, games, mapping), _, encoded = panel
    ids = {(live.DIRECT, q.prompt): i for i, q in enumerate(qs)}
    labels = s.cases()[0]
    if (
        len(ids) != 224
        or len(games) != 24
        or any(s.boundary(x) not in (labels[0], labels[2]) for x in mapping.values())
    ):
        raise ValueError("Wrong prompts")
    views = {}
    for order in p.ORDERS:
        iq, ig = b.indices(order)
        items = ([qs[j] for j in iq], [games[j] for j in ig], mapping)
        plan = {
            **s.files(k)[1],
            "role": f"system-{k}-{mode}-{order}",
            "mode": "reserve",
            "budget": live.BUDGET,
            "batch": live.BATCH,
            "controller": [live.reserve.CAP, live.reserve.END, live.reserve.LIMIT],
            "cases": digest(items[0]),
            "layouts": digest((live.GAME, items[1])),
            "inputs": encoded,
            "native": native,
        }
        live.verify_panel_inputs(plan, items)
        views[order] = (plan, items, ig)
    return views, ids


def layout(k, mode, panel=None):
    marker(k, mode)
    panel = panel or p.h.dataset()
    p.h.checked(p.h.TEACHER, panel)
    d.scores()
    native = s.built()
    views, ids = panels(k, mode, panel, native)
    paths, models = s.files(k)
    bank = s.state(k, mode)
    state_id = read(s.marker(k))["data"]["states"][mode]
    config = {
        "driver": checksum(Path(__file__)),
        "panel": read(p.h.marker(p.h.TEACHER))["checksum"],
        "runtime": s.runtime(),
        "scores": read(d.SCORE)["digest"],
        "plans": {k: x[0] for k, x in views.items()},
        "models": models,
        "bank": state_id,
        "extra": bank.stat().st_size,
        "bytes": sum(z.stat().st_size for z in (*paths, bank)),
    }
    return config, views, ids, paths, bank


def verify(setup):
    cfg, views, _, paths, bank = setup
    if (
        [checksum(z) for z in paths] != list(cfg["models"].values())
        or checksum(bank) != cfg["bank"]
        or s.runtime() != cfg["runtime"]
        or s.built() != views[b.FIRST][0]["native"]
        or cfg["driver"] != checksum(Path(__file__))
        or cfg["scores"] != read(d.SCORE)["digest"]
    ):
        raise ValueError("Deployment drift")


def checked(k, mode, panel):
    setup = layout(k, mode, panel)
    verify(setup)
    return setup[0], *p.checked(b.DUAL, marker(k, mode), setup)


def run(k, mode):
    dest = marker(k, mode)
    setup = layout(k, mode)
    verify(setup)
    if dest.exists():
        return p.checked(b.DUAL, dest, setup)
    cfg, views, ids, paths, bank = setup
    ROOT.mkdir(exist_ok=True, parents=True)
    log = dest.with_suffix(".log")
    data = {}
    with (
        log.open("w") as err,
        subprocess.Popen(
            [*s.command(paths), "play", str(bank)],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            if proc.stdout.readline().strip() != "READY":
                raise ValueError("Failed to initialize")
            for order in p.ORDERS:
                plan, items, _ = views[order]
                data[order] = p.collect(proc, ids, order, plan, items)
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Missing trials")
        finally:
            if proc.poll() is None:
                proc.terminate()
    report = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in report:
        raise ValueError("Changed placement")
    for result in data.values():
        result["buffers"] = p.budgets(report, b.DUAL, adapter=True)
        result["checksum"] = digest(result)
    verify(setup)
    s.c.save(dest, cfg, data, lambda file: p.checked(b.DUAL, file, setup))
    print(
        "Verified system trial",
        k,
        mode,
        "changed paths",
        sum(bool(v) for v in data[b.CHANGED]["divergence"]),
        flush=True,
    )


def jobs():
    from campaign import Work

    base = (*s.c.d.job().command[:-2], "dense_system_trial.py")
    for k, mode in STUDIES:
        prior = () if mode == s.SELF else (marker(k, s.SELF),)
        yield Work(
            "system-trial-" + k + "-" + mode,
            marker(k, mode),
            (*base, k, mode),
            (d.SCORE, s.marker(k), p.h.marker(p.h.TEACHER), *prior),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
