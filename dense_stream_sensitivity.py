"""Exploratory influence of individual reasoning pairs on native path scores."""

import math

import dense_stream_path_report as audit
from followups import row


def influence(original, edited, expected):
    import numpy as np

    if original.shape != edited.shape or original.ndim != 2 or len(original) != 32:
        raise ValueError("Expected 32 matched reasoning pairs")
    energy = np.einsum("ij,ij->i", original, original)
    change = energy - np.einsum("ij,ij->i", edited, edited)
    total = float(energy.sum())
    if not np.all(total > energy) or not np.isfinite(change).all():
        raise ValueError("Cannot omit a pair")
    gain = float(change.sum()) / total
    if not math.isclose(expected, gain, abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError("Mismatch with saved native path")
    omitted = (change.sum() - change) / (total - energy)
    return gain, int((change > 0).sum()), float(omitted.min()), float(omitted.max())


def observations(k):
    p = audit.p
    scores = audit.checked(k)["scores"]
    for arm in audit.path.ORDER:
        audit.path.checked(k, arm)
    raw, runs = audit.paths(k)

    def view(data, width, site):
        x = data[-audit.path.CHECK :, site * width : (site + 1) * width]
        return audit.r.plan.codes.views(x.astype(float))[5]

    for site in (25, 27, 52):
        parent = p.keep(view(raw, p.FULL, site), 1, p.EXPECTED[k])
        base = parent - view(runs[audit.BASE], p.WIDTH, site)
        for arm in audit.r.MODES:
            delta = parent - view(runs[arm], p.WIDTH, site)
            gain, n, low, high = influence(base, delta, scores[arm][site][5])
            yield row(
                p.EXPECTED[k], site, arm, f"{gain:.2%}", n, f"{low:.2%}", f"{high:.2%}"
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        audit.c.checked()
        print("| Group | Site | Fit | Recovery | Improved /32 | Minimum | Maximum |")
        print("|---:|---:|---|---:|---:|---:|---:|")
        for layout in audit.fold.LAYOUTS:
            print(*observations(layout), sep="\n")
