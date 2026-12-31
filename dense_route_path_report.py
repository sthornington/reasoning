"""Where the edited layer first diverges from the intended behavior."""

from collections import defaultdict

import dense_route_boundary_report as r
import dense_route_path as t
from dense_channel_report import table
from followups import row

v = t.v
START = "**How far does the fitted change travel?**"
COMPARE = (v.FIT, *r.CONTROLS, *t.EXTRA)
DIRECT = (v.JOINT, v.REST, *COMPARE)


def sustained(flags):
    if len(flags) != len(t.POINTS):
        raise ValueError("Missing residual observations")
    return next(
        (t.POINTS[k] for k in range(len(flags) - 2) if all(flags[k : k + 3])), "—"
    )


def values(items, work):
    # Scale over the same observations before taking ratios.
    d = sum(m[v.REST][0] for m in items)
    full = sum(m[v.FIT][0] for m in items)
    if not d > 0 or not full > 0:
        raise ValueError("No normalized contrast")
    err = [sum(m[arm][0 if work else 1] for m in items) / d for arm in COMPARE]
    spread = [sum(m[arm][0] for m in items) / full for arm in t.EXTRA]
    side = r.projection(items, v.FIT, 0, 1, work)
    return (*err, *spread, side[0], side[2], d / len(items), full / len(items))


def progress(series):
    if len(series) != len(t.FINAL):
        raise ValueError("Missing observations")
    sites = series[: len(t.POINTS)]
    loss = [x[0] >= min(x[1:3]) for x in sites]
    return (
        "yes" if loss[0] else "no",
        sustained(loss),
        sustained([x[0] >= 0.5 for x in sites]),
        sustained([x[5] >= 0.5 for x in sites]),
    )


def first(items):
    if any(g < 0 for _, g, _, _ in items) or len({i for i, _, _, _ in items}) != len(
        items
    ):
        raise ValueError("Expected distinct labeled decisions")
    solved = {k: {i for i, g, _, res in items if res[k] == g} for k in DIRECT}
    orig = solved[v.JOINT]
    return {
        k: (
            len(h),
            len(h - orig),
            len(orig - h),
            sum(m[k] != m[v.JOINT] for _, _, _, m in items),
        )
        for k, h in solved.items()
    }


def metrics(meta, records):
    grouped = defaultdict(list)
    for (domain, index, mode, gold), (path, best) in zip(meta, records, strict=True):
        if len(path) != len(t.FINAL):
            raise ValueError("Incomplete trajectory")
        grouped[domain, mode].append((index, gold, path, best))
    for (domain, mode), items in grouped.items():
        series = [
            values([path[j] for _, _, path, _ in items], domain in r.WORK)
            for j in range(len(t.FINAL))
        ]
        decisions = (
            first(items) if mode == "direct" and domain in ("logic", "cards") else {}
        )
        yield domain, mode, len(items), progress(series), series, decisions


def report():
    panels, events, curves, decisions = [], [], [], []
    for group in (v.OTHER, v.ARCHIVE):
        for w in (v.a.NARROW, v.a.WIDE):
            if not t.marker(w, group).is_file():
                continue
            meta, data, seconds = t.checked(w, group)
            panels.append(
                row(group, w, len(meta), len(v.repeats(len(meta))), f"{seconds:.2f}")
            )
            for domain, mode, n, early, series, actions in metrics(meta, data):
                labels = (group, w, domain, mode)
                events.append(row(*labels, n, *early))
                for pt, rec in zip(t.FINAL, series, strict=True):
                    curves.append(row(*labels, pt, *(f"{x:.6g}" for x in rec)))
                for arm, counts in actions.items():
                    decisions.append(row(w, domain, arm, n, *counts))
    if not panels:
        return []
    return [
        START
        + " [Protocol](ACTIVATIONS.md#where-does-the-fitted-change-stop-helping). Each run replayed the earlier nine conditions. Their recorded layer 2 measurements, final state and score distances and leading tokens had to match exactly. Full exchange and rollback also reproduced every measured last-position state. Seconds include repeats and exclude the pilot.",
        "",
        *table("Panel/Width/Histories/Repeated/Seconds", panels, 2),
        "A and F denote the last position after the attention and feed-forward additions at the indicated zero-based layer. Start miss marks failure to beat both controls at F2 alone. The next three columns give the start of the first three consecutive residual observations with that property. Miss means failing to beat both controls. Half error means fitted target error at least half the squared endpoint distance. Weak half means the weak change displaced Joint by at least half as much as the fitted change, in squared distance. A dash means no sustained event through F25. Normalization and output scores are excluded from these thresholds.",
        "",
        *table(
            "Panel/Width/Task/Ending/N/Start miss/Miss/Half error/Weak half", events, 4
        ),
        "Direct first choices only. Weak and reverse add one sixteenth or subtract all of the fitted difference from Joint at every position after layer 2. Gained, lost and changed compare each condition with Joint. A correct first token need not lead to a correct complete decision.",
        "",
        *table("Width/Task/Edit/N/Correct/Gained/Lost/Changed", decisions, 3),
        "The first five measurements are squared target errors relative to the squared distance from Joint to the later-position intervention. Work and logic target Joint, evidence targets the other endpoint. The next two are squared displacements from Joint relative to the full edit. Position and across are the fitted projection and perpendicular error as defined above. Span and full give mean squared distances per history to Joint for the later-position intervention and the fit. Each normalized column uses sums before division. Values on the score scale have different units from hidden states.",
        "",
        *table(
            "Panel/Width/Task/Ending/Point/Fit/Shuffle/Center/Weak/Reverse/Weak ratio/Reverse ratio/Position/Across/Span/Full",
            curves,
            5,
        ),
    ]
