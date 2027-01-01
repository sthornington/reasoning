"""Inspect the shared-coordinate prior without selecting or refitting any candidate."""

import math
from pathlib import Path

import dense_scale_inherit_fit as t
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
READY = t.ROOT / "anatomy.json"
PANELS = (*t.w.PANELS, "all")
METHODS = t.SLICE, t.MATCH, t.SHIFT
N = 20000


def config():
    return {
        "program": checksum(SCRIPT),
        "export": read(t.READY)["digest"],
        "held": read(t.HELD)["digest"],
        "driver": checksum(t.SCRIPT),
        "draws": N,
    }


def stats(goal, base, other, groups):
    import numpy as np

    def dots(a, b):
        return np.einsum("ij,ij->i", a, b, dtype=float)

    denom = dots(goal, goal)
    residual = goal - base
    delta = other - base
    energy = dots(delta, delta)
    credit = 2 * dots(delta, residual)
    error = dots(goal - other, goal - other) - dots(residual, residual)
    if not np.allclose(error, energy - credit, rtol=1e-9, atol=1e-10) or not np.all(
        np.isfinite(error)
    ):
        raise ValueError("Broken quadratic identity")
    ids = [i for family in groups for problem in family for i in problem]
    if sorted(ids) != list(range(len(goal))) or any(len(g) != 8 for g in groups):
        raise ValueError("Unpaired problem")
    total = float(denom.sum())
    scale = float((energy.sum() * dots(residual, residual).sum()) ** 0.5)
    if not total > 0 or not scale > 0:
        raise ValueError("Missing response")
    rng = np.random.default_rng(881023)
    change = np.zeros(N)
    denominator = np.zeros(N)
    wins = 0
    for family in groups:
        numer = np.array([error[group].sum() for group in family])
        d = np.array([denom[group].sum() for group in family])
        wins += int(np.sum(numer < 0))
        draws = rng.integers(0, len(d), size=(N, len(d)))
        change += numer[draws].sum(axis=1)
        denominator += d[draws].sum(axis=1)
    if np.min(denominator) <= 0:
        raise ValueError("Empty resample")
    lo, hi = np.quantile(change / denominator, [0.025, 0.975])
    return [
        float(energy.sum() / total),
        float(credit.sum() / total),
        float(credit.sum() / (2 * scale)),
        float(error.sum() / total),
        float(lo),
        float(hi),
        wins,
    ]


def baseline(m):
    return t.NONE if m == t.SLICE else t.BLANK


def checked(file=READY):
    held = t.tested()
    data = t.j.c.load(file, config())
    if set(data) != set(PANELS):
        raise ValueError("Wrong groups")
    for name, part in data.items():
        if set(part) != set(METHODS):
            raise ValueError("Missing contrast")
        for m, metrics in part.items():
            e, c, a, x, lo, hi, n = metrics
            if not (
                all(map(math.isfinite, metrics))
                and -1 <= a <= 1
                and e > 0
                and lo <= hi
                and math.isclose(e - c, x, abs_tol=1e-8)
                and math.isclose(
                    x, held[name][m] - held[name][baseline(m)], abs_tol=1e-8
                )
                and 0 <= n <= (32 if name == "all" else 16)
            ):
                raise ValueError("Did not recover independent error")
    return data


def run():
    import numpy as np

    import bit_tensors

    if READY.is_file():
        return checked()
    cfg = config()
    t.checked(verify=True)
    t.f.old.checked(verify=True)
    gg = bit_tensors.library()
    _, left, right = t.f.active(gg, t.f.GUIDE)
    goal = (t.f.features(t.p.TEST)[:, -1] @ left) @ right
    x = t.captured(t.p.TEST)[:, -1]
    base = t.get(gg, t.files(t.BASE)[1])
    values = {m: (x @ t.saved(gg, base, m, right)) @ right for m in t.ARMS}
    qs = t.w.joined()[0]
    keys = [
        (t.w.PANELS[i // t.w.N], qs[i].kind, qs[i].group)
        for i, *_ in t.f.v.sample(t.p.TEST)
    ]
    data = {}
    for name in PANELS:
        mask = np.array([name == "all" or a == name for a, b, c in keys])
        selected = [k for k, v in zip(keys, mask, strict=True) if v]
        groups = []
        for panel, kind in sorted({k[:2] for k in selected}):
            part = [k for k in sorted(set(selected)) if k[:2] == (panel, kind)]
            groups.append(
                [[i for i, k in enumerate(selected) if k == key] for key in part]
            )
        data[name] = {
            m: stats(goal[mask], values[baseline(m)][mask], values[m][mask], groups)
            for m in METHODS
        }
    t.j.c.save(READY, cfg, data, checked)
    print("Verified held decomposition", data["all"], flush=True)


def job():
    from campaign import Work

    return Work(
        "inherit-weight-anatomy",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--inherit-anatomy"),
        (t.HELD,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
