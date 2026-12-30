"""Check how the choice of prompts affects the aggregate assembly comparison."""

import math

import dense_tile_mixed as m
from followups import row


def changes(path):
    import numpy as np

    raw = np.memmap(
        path.with_suffix(".bin"), mode="r", dtype="f", shape=(256, m.i.STRIDE // 4)
    )
    return [
        np.stack(m.x.b.f.e.views(raw[:, j * 3072 : (j + 1) * 3072].astype("d"))[4:])
        for j in (51, 52)
    ]


def power(x):
    import numpy as np

    return np.einsum("ijk,ijk->ij", x, x)


def ratios(error, norm):
    import numpy as np

    if (
        error.shape != (4, 32)
        or norm.shape != error.shape
        or not np.isfinite(error).all()
        or not np.isfinite(norm).all()
        or (norm.sum(1) <= 0).any()
    ):
        raise ValueError("Expected four complete nonempty views")
    return error.sum(1) / norm.sum(1)


def sensitivity(gap, norm):
    import numpy as np

    ratios(gap, norm)
    effects = []
    for h in range(40):
        a, b = gap.copy(), norm.copy()
        if h < 32:
            a[:3, h] = b[:3, h] = 0
        else:
            block = slice(4 * (h - 32), 4 * (h - 31))
            a[3, block] = b[3, block] = 0
        effects.append(ratios(a, b).mean())
    reasoning = np.sum((gap[:3] / norm[:3].sum(1, keepdims=True)).sum(0) < 0)
    tools = np.sum(gap[3].reshape(8, 4).sum(1) < 0)
    return (
        int(reasoning),
        int(tools),
        sum(int(z < 0) for z in effects),
        min(effects),
        max(effects),
    )


def audit():
    m.d.checked(m.d.WIDE)
    wide = changes(m.d.marker(m.d.WIDE))
    norms = [power(v) for v in wide]
    results = {}
    lines = []
    for k in (m.BASE, m.x.b.m.LEVEL, *m.ORDER):
        if k in m.ORDER:
            path = m.marker(k, m.TRACE)
            doc = m.checked(k, m.TRACE)
        else:
            path = m.d.marker(k)
            doc = m.d.checked(k)
        states = changes(path)
        values = [power(a - b) for a, b in zip(states, wide, strict=True)]
        for j, (v, norm) in enumerate(zip(values, norms, strict=True)):
            view = ratios(v, norm)
            if not math.isclose(view.mean(), doc["errors"][j + 3][1], abs_tol=1e-11):
                raise ValueError("Mismatch against verified native scores")
            lines.append(row(k, ("25", "Norm")[j], *(f"{z:.5f}" for z in view)))
        results[k] = values
    for k in (m.BASE, m.x.BRANCH, m.x.ROTATE, m.x.b.m.LEVEL):
        for j, norm in enumerate(norms):
            gap = results[m.x.CORRECT][j] - results[k][j]
            a, b, w, lo, hi = sensitivity(gap, norm)
            lines.append(row(k, ("25", "Norm")[j], a, b, w, f"{lo:+.6f}", f"{hi:+.6f}"))
    return lines


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        print("\n".join(audit()))
