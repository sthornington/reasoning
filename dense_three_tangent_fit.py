"""Screen teacher-gradient constraints, save and check equal-size edited models."""

import sys
from pathlib import Path

import dense_three_tangent_math as factors
import dense_three_twin_fit as source
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = source.cap.ROOT / "verified-derivatives"
fit = isolated(source)
fit.SCRIPT, fit.ROOT, fit.factors = SCRIPT, ROOT / "heads", factors
fit.EDITS, fit.ORDER = factors.EDITS, factors.ORDER
original = fit.config


def config(cut):
    return {
        **original(cut),
        "parent": checksum(source.SCRIPT),
        "runner": checksum(SCRIPT.with_name("dense_three_twin_trial.py")),
        "basis": checksum(Path(source.factors.__file__)),
        "rate": factors.RATE,
    }


fit.config = config


def marker(cut):
    return ROOT / fit.marker(cut).name


def audit(cut):
    import numpy as np

    doc = fit.checked(cut)

    def rows(a):
        return (
            np.frombuffer(fit.head(cut, a).read_bytes()[-32 * fit.W :], "<f4")
            .reshape(8, fit.W)
            .astype(float)
        )

    w = rows(fit.BASE)
    for a in fit.EDITS:
        d = rows(a) - w
        if a != factors.FREE:
            fixed = d[4:] if a == factors.GATE else d[:4]
            if np.any(fixed):
                raise ValueError("Unintended coordinate changed")
        if (
            a not in (factors.FREE, factors.GATE, factors.VALUE)
            and np.max(np.abs(d[4:] - d[4])) > 1e-6
        ):
            raise ValueError("Values have unequal increments")
    if not np.allclose(
        rows(factors.REVERSE) + rows(factors.COMMON), 2 * w, rtol=0, atol=1e-6
    ):
        raise ValueError("Changed control magnitude")
    return doc


def screen_config(cut):
    return {**config(cut), "fit": read(fit.marker(cut))["digest"]}


def checked(cut, file=None):
    doc = fit.prior.fitted.local.STORE.load(file or marker(cut), screen_config(cut))
    scores = doc["scores"]
    if len(scores) != len(factors.GRID) or len(scores) != 72:
        raise ValueError("Incomplete exploratory screen")
    saved = fit.checked(cut)
    for key, counts in zip(factors.GRID, scores, strict=True):
        if len(counts) != 5 or any(
            type(c) != int or not 0 <= c <= n
            for c, n in zip(counts, fit.SIZES[:5], strict=True)
        ):
            raise ValueError("Bad screen count")
        mode, ridge, target, rate = key
        if (ridge, target, rate) == (
            factors.solver.RIDGE,
            "long",
            factors.RATE,
        ) and counts != saved["held"][mode]["total"][:5]:
            raise ValueError("Reopened fit disagrees with analytic screen")
    return doc


def run(cut):
    fit.run(cut)
    audit(cut)
    if marker(cut).exists():
        return checked(cut)
    cfg = screen_config(cut)
    x, h, w, guard = fit.load(cut)
    qs, keys, votes, _ = fit.observations(cut)
    coords = factors.sweep(x, guard, h + x @ w, keys, votes)
    counts = [
        fit.diagnostic(qs, keys, coords[key])["total"][:5] for key in factors.GRID
    ]
    if cfg != screen_config(cut):
        raise ValueError("Changed screen inputs")
    fit.prior.fitted.local.STORE.save(
        marker(cut), cfg, {"scores": counts}, lambda p: checked(cut, p)
    )
    print("Verified", cut, len(counts), "configurations", flush=True)


def job(cut):
    from campaign import Work

    return Work(
        "tangent-fit-" + cut,
        marker(cut),
        ("flock", ".local/twin-fit.lock", "./run-block-cut", "--tangent-fit", cut),
        (source.marker(cut), source.cap.marker(cut)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (name,) = sys.argv[1:]
        run(name)
