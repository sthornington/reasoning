"""Measure route comparisons on recombined wording, including the exact interaction."""

import sys
from pathlib import Path

import dense_three_mix_fit as fit
import dense_three_syntax_study as earlier
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
data = earlier.data
SHARED = fit.old.ORIGINAL
GATE, VALUE = fit.old.factors.GATE, fit.old.factors.VALUE
SUM = "additive"
ARMS = (fit.BASE, SHARED, GATE, VALUE, SUM, fit.JOINT, *fit.EDITS)
GROUPS = {
    "original": [(data.FLIGHT, data.TRAVEL), (data.ROAD, data.REACH)],
    "mixed": [(data.FLIGHT, data.REACH), (data.ROAD, data.TRAVEL)],
    "order": [(p, k) for p in data.PANELS for k in (data.FRONT, data.BACK)],
    "every": [(p, k) for p in data.PANELS for k in data.KINDS],
}
SIZES = (384, 192, 192, 96, 32)


def marker(cut):
    return fit.marker(cut).with_name(cut + "-language.json")


def config(cut):
    return {
        "driver": checksum(SCRIPT),
        "analysis": checksum(earlier.SCRIPT),
        "weights": read(fit.marker(cut))["digest"],
        "controls": read(earlier.marker(cut))["digest"],
        "captures": [
            read(earlier.capture.marker(p, cut))["digest"] for p in data.PANELS
        ],
    }


def checked(cut, file=None):
    doc = fit.store.load(file or marker(cut), config(cut))
    baseline = earlier.checked(cut)
    fit.checked(cut)
    if not 0 <= doc["error"] < 1e-9 or set(doc["counts"]) != set(ARMS):
        raise ValueError("Missing comparison or incorrect interaction")
    for a, results in doc["counts"].items():
        if set(results) != set(GROUPS) | {p + "-" + k for p, k in GROUPS["every"]}:
            raise ValueError("Incomplete factorial study")
        for name, counts in results.items():
            if len(counts) != 5 or any(
                type(i) != int or not 0 <= i <= n
                for i, n in zip(counts, SIZES, strict=True)
            ):
                raise ValueError("Invalid route counts")
            if name in GROUPS:
                for p, k in GROUPS[name]:
                    if any(
                        i > j for i, j in zip(counts, results[p + "-" + k], strict=True)
                    ):
                        raise ValueError("Invalid paired count")
        if a in (fit.BASE, SHARED):
            for p, k in GROUPS["every"]:
                if (
                    results[p + "-" + k]
                    != baseline["panels"][p]["start" if a == fit.BASE else "edit"][k][
                        :5
                    ]
                ):
                    raise ValueError("Prior control does not reproduce")
    return doc


def interaction(h, w, x):
    """Remove only the gate-times-value cross term, retaining both main effects."""
    import numpy as np

    signal = {}
    for a, m in w.items():
        signal[a] = fit.solver.signal_and_jacobian(h + x @ m)[0]
    signal[SUM] = signal[GATE] + signal[VALUE] - signal[SHARED]
    original = h + x @ w[SHARED]
    joined = h + x @ w[fit.JOINT]

    def coefficient(v):
        return fit.solver.signal_and_jacobian(v)[1][:, 4:]

    term = (
        (coefficient(joined) - coefficient(original))
        * (joined[:, 4:] - original[:, 4:])
    ).sum(axis=1)
    error = float(np.max(np.abs(signal[fit.JOINT] - signal[SUM] - term)))
    if not error < 1e-9:
        raise ValueError("Nonmatching gate and value rows")
    return signal, error


def score(qs, values):
    signs = earlier.gate.signs(qs, values)
    hits = earlier.cross.measure(
        qs, [[q.uid, s, 1, True, None] for q, s in zip(qs, signs, strict=True)]
    )[0]
    return {
        k: [{t[1:] for t in hits[u] if t[0] == k} for u in fit.UNITS]
        for k in data.KINDS
    }


def combine(parts):
    results = {
        p + "-" + k: [len(hit) for hit in parts[p, k]] for p, k in GROUPS["every"]
    }
    for name, pairs in GROUPS.items():
        results[name] = [
            len(set.intersection(*(parts[p, k][j] for p, k in pairs)))
            for j in range(len(SIZES))
        ]
    return results


def run(cut):
    if marker(cut).exists():
        return checked(cut)
    fit.checked(cut)
    cfg = config(cut)
    w = {a: fit.matrix(cut, a) for a in ARMS if a != SUM}
    parts = {a: {} for a in ARMS}
    error = 0
    for p in data.PANELS:
        qs = data.questions()[data.section(p)]
        x, h = fit.states(earlier.capture.stage(p, cut).checked())
        signals, err = interaction(h, w, x)
        error = max(error, err)
        for a, v in signals.items():
            for k, hit in score(qs, v).items():
                parts[a][p, k] = hit
    doc = {"error": error, "counts": {a: combine(v) for a, v in parts.items()}}
    if cfg != config(cut):
        raise ValueError("Study changed")
    fit.store.save(marker(cut), cfg, doc, lambda p: checked(cut, p))
    for a, v in doc["counts"].items():
        print(cut, a, [(k, v[k][0], v[k][3]) for k in GROUPS], flush=True)


def jobs():
    from campaign import Work

    for cut in fit.CUTS:
        yield Work(
            "mix-sign-" + cut,
            marker(cut),
            ("flock", ".local/twin-fit.lock", "./run-block-cut", "--mix-sign", cut),
            (fit.marker(cut), earlier.marker(cut)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (cut,) = sys.argv[1:]
        run(cut)
