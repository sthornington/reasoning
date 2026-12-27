"""Test whether changing the channel order changes which repair works."""

import display_trial as d
import held_rules as rules
import norm_transfer as n
from followups import row
from trained_report import overlap

ORIGINAL, PARTIAL, FULL = "cut-before", n.SOURCE, "cut-after"
LAYOUTS = {
    ORIGINAL: ("Original", "gain-before", "gain-replay-before"),
    PARTIAL: ("Nineteen", n.TEACHER, None),
    FULL: ("All", "gain-after", "gain-replay-after"),
}
COPIES = {k: p for p, (_, _, k) in LAYOUTS.items() if k}


def copy_gains(g, modules, donor):
    """Only transfer residual-coordinate scales shared across the two layouts."""
    import torch

    raw = n.base.decode(g, n.b.path(PARTIAL), n.b.checked(PARTIAL)["sha256"])
    source = n.base.decode(g, n.path(n.TEACHER), donor)
    values = {}
    for name, module in modules.items():
        if any(book[name].tensor_type.name != "F32" for book in (raw, source)):
            raise ValueError("Non-float scale")
        old = torch.from_numpy(raw[name].data.copy().reshape(-1)).to(
            module.weight.device
        )
        if not torch.equal(old, module.weight.float()):
            raise ValueError("Mismatched original scale")
        ref = torch.from_numpy(source[name].data.copy().reshape(-1))
        w = ref.to(module.weight)
        if not torch.equal(ref, w.float().cpu()):
            raise ValueError("Inexact transfer")
        values[name] = w
    return values


def scores(k):
    """Keep correct verdicts, minimal paths and full rule starts apart."""
    if not all(
        p.exists()
        for p in (n.h.marker(k, d.s.MODE), rules.marker(k, d.s.MODE), d.s.marker(k))
    ):
        return None
    ms = n.h.checked(k, d.s.MODE)
    evidence = {
        q["uid"] for q, r in zip(n.h.questions(), ms, strict=True) if r["minimal"]
    }
    _, starts, maps, _ = rules.checked(k, d.s.MODE)
    observations = d.verified(k)
    exact, cited, right, minimal = (
        {i for i, r in observations.items() if r[field]}
        for field in ("path", "cited", "correct", "minimal")
    )
    if not (minimal <= right <= cited and minimal <= exact):
        raise ValueError("Inconsistent scoring")
    return evidence, starts, maps, exact, cited, right, minimal


def matched(order, ref, other, a, z):
    return row(
        order,
        ref,
        other,
        *overlap(a[1], z[1]),
        *overlap(a[5], z[5]),
        *overlap(a[6], z[6]),
    )


def tables():
    results = {}
    for p, (label, fit, replay) in LAYOUTS.items():
        for method, k in (("None", p), ("Refit", fit), ("Transfer", replay)):
            if k and (score := scores(k)) is not None:
                results[label, method] = score
    table, detail = [], []
    teacher = scores("teacher")
    for (label, method), values in results.items():
        table.append(
            row(
                label,
                method,
                *map(len, values),
                len(teacher[5] - values[5]) if teacher else "–",
            )
        )
        if label != "Original" and (base := results.get(("Original", method))):
            detail.append(matched(method, "Original", label, base, values))
        if method == "Transfer" and (base := results.get((label, "Refit"))):
            detail.append(matched(label, "Refit", "Transfer", base, values))
    return table, detail


def report():
    table, detail = tables()
    if not table:
        return []
    return [
        "## Does sorting change what we can repair?",
        "",
        "Each [channel order](ACTIVATIONS.md#does-channel-order-change-what-can-be-repaired) uses the same joint selection criterion, 2,692,905,984 parameters and 1,572,387,744 bytes. Only the feed-forward channels are reordered. Quantization groups and the weights retained after deletion can both change. Refit uses the same teacher examples, batch order and 72 updates in each file. Transfer applies the nineteen-layer model’s fitted scales to another order with no further training. The residual coordinates receiving those scales never changed order.",
        "",
        "Evidence counts minimal successes on 96 questions. Starts and Maps count sets of six and eighteen correct unaided replies. The last five columns use 384 trials in two editions of the changed catalog. Exact counts correct calls alone. Cited requires the right records and printed values. Right also requires a correct verdict. Minimal excludes redundant calls. Missed counts grounded successes of the direct teacher lost by this file. All runs allow 24 tokens per turn.",
        "",
        "| Sorted layers | Scale edit | Evidence /96 | Starts /48 | Maps /16 | Exact /384 | Cited | Right | Minimal | Missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "Compare the same fit across orders, or two ways of repairing a single order. Each group records the first file’s successes kept or lost by the second, followed by successes added. The same twelve exhibits are used repeatedly. These are exploratory comparisons on development tasks.",
        "",
        "| Fixed | From | To | Starts kept | Lost | Added | Right kept | Lost | Added | Minimal kept | Lost | Added |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *detail,
        "",
    ]
