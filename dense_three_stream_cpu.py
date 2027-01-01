"""Run independent CPU pilots on the temporary exports and reopen the original."""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_stream_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated

prior = fit.rank.states.pilot
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "cpu"
READY = ROOT / "restore.json"
data, bridge, selection = prior.data, prior.bridge, prior.selection


@cache
def stage():
    z = isolated(prior)
    z.SCRIPT, z.ROOT = SCRIPT, ROOT
    z.fit = SimpleNamespace(**vars(fit))
    z.fit.parent = fit.parent.parent
    z.inputs = prior.inputs
    cfg = z.config
    z.config = lambda a: {
        **cfg(a),
        "pilot": checksum(prior.SCRIPT),
        "source_control": checksum(prior.READY),
        "writer": checksum(fit.pack.SCRIPT),
    }
    return z


def results(a):
    result = stage().results(a)
    if a == fit.BASE and result[:2] != prior.results(prior.fit.BASE)[:2]:
        raise ValueError("Unchanged physical reference did not reproduce")
    return result


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = fit.checked()["files"]
    z = stage()
    for a in fit.ORDER:
        if not z.marker(a).is_file():
            with fit.opened(a) as paths:
                z.fit.MODEL = paths[0]
                z.fit.side = lambda name, adapter=paths[1]: adapter
                z.run_one(a, cfg)
        records, h, sec, rss = results(a)
        print(
            "Verified rebuilt model",
            a,
            len(records),
            len(h),
            round(sec, 2),
            round(rss, 1),
            flush=True,
        )
    if fit.checked()["files"] != cfg:
        raise ValueError("Changed recipe")


def job():
    from campaign import Work

    return Work(
        "stream-cpu",
        READY,
        ("flock", ".local/stream-pilot.lock", "python3", "-B", SCRIPT.name),
        (fit.READY, prior.READY, prior.runner.native(prior.runner.CPU).BUILD),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
