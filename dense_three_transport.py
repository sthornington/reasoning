"""Predict the effect of four-row edits from earlier natural activations, then deploy."""

import math
import sys
from functools import cache
from pathlib import Path

import dense_three_budget_fit as fit
import dense_three_cutoff_trial as prior
import dense_three_gate_capture as data
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "forecast"
READY = ROOT / "scores.json"
PANEL = data.PANEL
ARMS = (fit.QUIET, *fit.EDITS)
STORE = fit.teacher.store


@cache
def engine():
    z = isolated(prior)
    z.SCRIPT, z.fit, z.ROOT = SCRIPT, fit, ROOT
    s = z.stage(PANEL)
    cfg = s.config
    s.config = lambda p, a: {
        **cfg(p, a),
        "source_driver": checksum(prior.SCRIPT),
        "forecast": read(READY)["digest"],
    }
    return s


def marker(arm):
    return engine().marker(PANEL, arm)


def config():
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(fit.SCRIPT),
        "fit": read(fit.READY)["digest"],
        "activations": [read(j.marker)["digest"] for j in data.jobs()],
        "inputs": read(data.trial.fresh.READY)["digest"],
        "order": digest([q.uid for q in data.trial.stage(PANEL).cases.questions()]),
    }


@cache
def checked(file=READY):
    result = STORE.load(file, config())
    if set(result) != set(ARMS):
        raise ValueError("Missing forecast")
    for scores in result.values():
        if len(scores) != 2304 or not all(math.isfinite(x) for x in scores):
            raise ValueError("Invalid predictions")
    actual = data.trial.stage(PANEL).checked(PANEL, fit.QUIET)[1]
    if not all(
        math.isclose(a, b, abs_tol=5e-4, rel_tol=2e-4)
        for a, b in zip(actual, result[fit.QUIET], strict=True)
    ):
        raise ValueError("Reference gate mismatch")
    return result


def estimate(x, gate, up, delta):

    if (
        x.shape[1] != delta.shape[1]
        or gate.shape != up.shape
        or gate.shape != (len(x), 4)
        or len(delta) != 4
    ):
        raise ValueError("Malformed edit")
    return (fit.prev.features(gate) * (up + 0.5 * x @ delta.T)).sum(axis=1)


def run():
    if READY.is_file():
        return checked()
    import numpy as np

    fit.checked()
    offset = fit.writer.checked()["offsets"][1]

    def read_rows(arm):
        path = fit.parent.path(arm) if arm == fit.QUIET else fit.path(arm)
        return (
            np.fromfile(path, dtype="<f2", count=4 * fit.w.W, offset=offset)
            .astype(float)
            .reshape(4, fit.w.W)
        )

    ref = read_rows(fit.QUIET)
    shifts = {a: read_rows(a) - ref for a in ARMS}
    output = {a: np.full(2304, np.nan) for a in ARMS}
    for k in data.KINDS:
        rec = data.recorder(k)
        matrix = (
            np.fromfile(rec.checked(), dtype="<f4", count=rec.N * (fit.w.W + 12))
            .astype(float)
            .reshape(rec.N, -1)
        )
        x, u, g, _ = np.split(matrix, [fit.w.W, fit.w.W + 4, fit.w.W + 8], axis=1)
        for arm, delta in shifts.items():
            output[arm][data.indices(k)] = estimate(x, g, u, delta)
    if not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError("Missing activation")
    ROOT.mkdir(parents=True, exist_ok=True)
    STORE.save(READY, config(), {a: v.tolist() for a, v in output.items()}, checked)
    print("Verified four row predictions", len(output), len(x) * 2, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "transport-signals",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--transport-signals",
        ),
        (fit.READY, *(j.marker for j in data.jobs())),
    )
    deps = [
        READY,
        fit.READY,
        prior.previous.control.runner.BUILD,
        prior.previous.control.gain.READY,
        data.trial.marker(PANEL, fit.RESET),
        data.trial.fresh.DEST,
    ]
    # Quiet has already run on exactly these inputs. Use its checked responses.
    for arm in (fit.BASE, *fit.EDITS, fit.RESET):
        yield Work(
            "transport-" + arm,
            marker(arm),
            (*fit.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(marker(arm))


def actual(arm):
    if arm == fit.QUIET:
        return data.trial.stage(PANEL).checked(PANEL, arm)
    return engine().checked(PANEL, arm)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            run()
        else:
            (arm,) = sys.argv[1:]
            engine().run(PANEL, arm)
