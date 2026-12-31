"""Reconstruct the refitted channels on frozen transfer inputs. No downstream inference."""

import dense_scale_after_fit as fit
from route_revision import report_identifiers

d = fit.d
impact = fit.impact


def audit():
    import numpy as np

    import bit_tensors

    fit.checked(verify=True)
    unit = d.checked(verify=True)
    gg = bit_tensors.library()
    pair = unit["pair"]
    _, ref, paths = d.t.d.deployment(d.x.FIT)
    d.t.r.t.a.verify(ref, paths)
    _, base, scale, _, _ = d.material(gg, paths, pair)
    z = impact.z
    z.stage().checked(d.c.BASE, verify=True)
    fit.a.validate(d.c.BASE)
    ids = z.t.panel().study()[z.s.TEST]
    read = d.l.normalize(impact.states(z.stage(), d.c.BASE, d.K))
    x = read * scale
    raw = d.l.normalize(impact.states(fit.a.stage(), d.c.BASE, d.K))[: fit.a.N]

    def power(paths, x):
        mats = {q.name: q.data for q in gg.GGUFReader(str(paths[1])).tensors}

        def factor(name, b):
            return b + mats[name + d.HI][pair].astype(float) @ mats[name + d.LO].astype(
                float
            )

        g = x @ factor(d.a.GATE, base[0]).T
        u = x @ factor(d.a.UP, base[1]).T
        value = (
            base[2]
            + mats[d.a.DOWN + d.HI][:, 4:6].astype(float)
            @ mats[d.a.DOWN + d.LO][4:6, pair].astype(float)
            / 4
        )
        return np.linalg.norm(
            (g / (1 + np.exp(-np.clip(g, -100, 100))) * u) @ value.T, axis=1
        )

    ref = np.median(power(d.files("own"), raw * scale))
    if not ref > 0:
        raise ValueError("Missing reference")
    for m in ("own", *fit.ARMS):
        arr = power((d if m == "own" else fit).files(m), x).reshape(3, -1) / ref
        if not np.isfinite(arr).all():
            raise ValueError("Nonfinite channel size")
        if m == "own":
            original = arr
        if m == "half" and not np.allclose(arr, original / 2, atol=1e-3, rtol=2e-3):
            raise ValueError("Failed half-strength reconstruction")
        for fam in fit.t.KINDS:
            ix = [q.kind == fam for q in ids]
            print(m, fam, np.round(np.median(arr[:, ix], axis=1), 3))


if __name__ == "__main__":
    with report_identifiers():
        audit()
