"""Check the consistency of the published sign counts across the eight route scenarios."""

from collections import Counter

import dense_three_mix_study as study
from dense_three_tail_report import clustered

fit, data = study.fit, study.data


def contrast(before, after):
    if any(type(key[0]) != int or not 0 <= key[0] < 8 for key in before | after):
        raise ValueError("Invalid scenario")
    wins = Counter(x[0] for x in after - before)
    losses = Counter(x[0] for x in before - after)
    differences = [wins[i] - losses[i] for i in range(8)]
    return (
        len(after - before),
        len(before - after),
        sum(x > 0 for x in differences),
        sum(x < 0 for x in differences),
        *clustered(differences),
    )


def replay(cut):
    """Recompute intersections on the original captured states. Verify every published cell."""
    doc = study.checked(cut)
    w = {a: fit.matrix(cut, a) for a in study.ARMS if a != study.SUM}
    parts = {a: {} for a in study.ARMS}
    for p in data.PANELS:
        qs = data.questions()[data.section(p)]
        x, h = fit.states(study.earlier.capture.stage(p, cut).checked())
        signals, _ = study.interaction(h, w, x)
        for a, v in signals.items():
            for k, hit in study.score(qs, v).items():
                parts[a][p, k] = hit
    if any(study.combine(v) != doc["counts"][a] for a, v in parts.items()):
        raise ValueError("Saved counts changed during recomputation")
    return parts


def rows(cut):
    parts = replay(cut)
    for name, pairs in study.GROUPS.items():
        for u in ("answer", "both"):
            i = fit.UNITS.index(u)
            hits = {
                a: set.intersection(*(v[p, k][i] for p, k in pairs))
                for a, v in parts.items()
            }
            for old, new in (
                (study.SUM, fit.JOINT),
                (fit.JOINT, fit.ROTATE),
                (fit.JOINT, fit.FULL),
                (fit.SHUFFLE, fit.FULL),
            ):
                yield (cut, name, u, old, new, *contrast(hits[old], hits[new]))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        results = [item for c in fit.CUTS for item in rows(c)]
    print("Cut Panel Unit Before After Gained Lost Improved Worsened Net Low High")
    for item in results:
        print(*item)
