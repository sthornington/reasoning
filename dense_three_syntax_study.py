"""Measure which factor of the shared weight change is sensitive to wording."""

from dense_three_group_screen import GROUP  # isort: skip

import math
import sys
from pathlib import Path

import dense_three_detour_report as reports
import dense_three_gate_report as gate
import dense_three_syntax_capture as capture
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
data, fit = capture.data, capture.fit
f = fit.factors
trial = data.selected.trial
W = fit.W
store = fit.prior.fitted.local.STORE
MODES = ("start", "edit", "gate", "value", "both", "other")
cross = isolated(reports.cross)
cross.data = data


def marker(cut):
    if cut not in capture.CUTS:
        raise ValueError("Wrong student")
    return data.ROOT / (cut + ".json")


def config(cut):
    return {
        "analysis": checksum(SCRIPT),
        "programs": [
            checksum(Path(z.__file__))
            for z in (capture, data, gate, reports, cross, f, f.solver)
        ],
        "group": GROUP,
        "states": [read(capture.marker(p, cut))["digest"] for p in data.PANELS],
        "weights": [checksum(fit.head(cut, a)) for a in (fit.BASE, f.COMMON)],
        "baseline": [
            read(trial.marker(data.known.PLAIN, cut, a))["digest"]
            for a in (fit.BASE, f.COMMON, fit.RESET)
        ],
    }


def checked(cut, file=None):
    doc = store.load(file or marker(cut), config(cut))
    if not 0 <= doc["error"] < 2.0e-5 or set(doc["panels"]) != set(data.PANELS):
        raise ValueError("Live comparison disagrees with decomposition")
    for p, results in doc["panels"].items():
        if set(results) != set(MODES):
            raise ValueError("Missing intervention")
        for kinds in results.values():
            if set(kinds) != set(data.KINDS):
                raise ValueError("Missing wording")
            for vals in kinds.values():
                if (
                    len(vals) != 8
                    or not all(math.isfinite(x) for x in vals)
                    or any(
                        type(x) != int or not 0 <= x <= n
                        for x, n in zip(
                            vals[:5] + vals[7:],
                            [384, 192, 192, 96, 32, 192],
                            strict=True,
                        )
                    )
                ):
                    raise ValueError("Malformed diagnostics")
        if p == data.FLIGHT and any(
            results[a][data.TRAVEL] != results["edit"][data.TRAVEL]
            for a in ("gate", "value", "both")
        ):
            raise ValueError("Self patch changed the signal")
    return doc


def states(p, cut):
    import numpy as np

    path = capture.stage(p, cut).checked()
    n = data.prior.N
    raw = np.fromfile(path, "<f4", count=n * (W + 12)).reshape(n, -1).astype(float)
    x, u, g, products = np.split(raw, [W, W + 4, W + 8], axis=1)
    if not np.isfinite(raw).all() or not np.allclose(
        g * np.exp(-np.logaddexp(0.0, -g)) * u, products, rtol=2.0e-4, atol=2.0e-4
    ):
        raise ValueError("Wrong gate or value order")

    def rows(a):
        return (
            np.frombuffer(fit.head(cut, a).read_bytes()[-32 * W :], "<f4")
            .reshape(8, W)
            .T.astype(float)
        )

    w, updated = rows(fit.BASE), rows(f.COMMON)
    if not np.array_equal(w[:, :4], updated[:, :4]):
        raise ValueError("Changed gates")
    h = np.column_stack([g, u])
    base, derivative = f.solver.signal_and_jacobian(h + x @ w)
    values = x @ (updated[:, 4:] - w[:, 4:])
    gates = derivative[:, 4:]
    live = f.solver.signal_and_jacobian(h + x @ updated)[0]
    if not np.allclose(base + (gates * values).sum(1), live, atol=1.0e-9, rtol=1.0e-9):
        raise ValueError("Nonlinear value change")
    return base, gates, values


def exchange(index):
    # Match by all factors except question form. Other is the wrong-record control.
    own, other = [], []
    for _, n, x, y, q, d, c in sorted(index, key=index.get):
        own.append(index[data.TRAVEL, n, x, y, q, d, c])
        other.append(index[data.TRAVEL, n, x, y, 1 - q, d, c])
    return own, other


def changes(current, reference, index):
    import numpy as np

    _, g, v = current
    _, g0, v0 = reference
    own, other = exchange(index)

    def effect(gg, vv):
        return (gg * vv).sum(1)

    return {
        "start": np.zeros(len(index)),
        "edit": effect(g, v),
        "gate": effect(g0[own], v),
        "value": effect(g, v0[own]),
        "both": effect(g0[own], v0[own]),
        "other": effect(g0[other], v0[other]),
    }


def verify(cut, qs, start, inc):
    p = data.known.PLAIN
    trial.verify(p, cut)
    z = trial.stage(p, cut)
    old = data.known.questions()[data.known.section(p)]
    idx = {q.prompt: i for i, q in enumerate(old)}
    errors = []
    for a, h in ((fit.BASE, start), (f.COMMON, start + inc)):
        live = z.checked(p, a)[1]
        errors.extend(
            abs(float(h[i]) - live[idx[q.prompt]])
            for i, q in enumerate(qs)
            if q.kind == data.TRAVEL
        )
    if len(errors) != 768 or max(errors) >= 2.0e-5:
        raise ValueError("Prior decoder does not match reconstructed comparisons")
    return max(errors)


def analyze(qs, index, base, inc):
    signs = gate.signs(qs, base + inc)
    hits = cross.measure(
        qs, [[q.uid, s, 1, True, None] for q, s in zip(qs, signs, strict=True)]
    )[0]
    return {
        k: [
            *(len(reports.subset(hits[u], k)) for u in fit.UNITS),
            *reports.contrasts(index, inc.tolist(), k),
        ]
        for k in data.KINDS
    }


def run(cut):
    if marker(cut).exists():
        return checked(cut)
    data.selected.checked(cut)
    cfg = config(cut)
    result = {"panels": {}}
    reference = states(data.FLIGHT, cut)
    for p in data.PANELS:
        current = reference if p == data.FLIGHT else states(p, cut)
        qs = data.questions()[data.section(p)]
        index = data.pairs(qs)
        inc = changes(current, reference, index)
        if p == data.FLIGHT:
            result["error"] = verify(cut, qs, current[0], inc["edit"])
        out = {name: analyze(qs, index, current[0], part) for name, part in inc.items()}
        result["panels"][p] = out
        for k in data.KINDS:
            print(p, k, [out[a][k][0] for a in MODES], out["edit"][k][-1], flush=True)
    if config(cut) != cfg:
        raise ValueError("Changed wording experiment")
    store.save(marker(cut), cfg, result, lambda p: checked(cut, p))


def jobs():
    from campaign import Work

    for cut in capture.CUTS:
        yield Work(
            "syntax-study-" + cut,
            marker(cut),
            ("flock", ".local/twin-fit.lock", "./run-block-cut", "--syntax-study", cut),
            (
                *(capture.marker(p, cut) for p in data.PANELS),
                trial.marker(data.known.PLAIN, cut, fit.RESET),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (name,) = sys.argv[1:]
        run(name)
