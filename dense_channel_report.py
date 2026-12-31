"""Aggregate native transfer, behavior and early final-answer interventions."""

import math
import struct

import dense_channel_trial as t
import dense_joint_budget_report as replay
import dense_joint_deadline as stop
from followups import row
from width_study import read

bridge = replay.bridge
a, probe = t.a, t.probe
START = "**Can a first-token change transfer across removal of feed-forward channels?**"


def table(head, items, textcols):
    if not items:
        return []
    headings = head.split("/")
    lines = [
        row(*headings),
        "|" + "---|" * textcols + "---:|" * (len(headings) - textcols),
        *items,
    ]
    if any(line.count("|") != len(headings) + 1 for line in lines):
        raise ValueError("Missing columns")
    return [*lines, ""]


def duplicates():
    archive = a.cap.wide
    archive.checked()
    unit = struct.Struct("<8448f")
    if archive.STRIDE != 25 * 5 * unit.size:
        raise ValueError("Different archive")
    shared = total = 0.0
    with archive.BINARY.open("rb") as raw:
        for i in range(512, 768):
            raw.seek(i * archive.STRIDE + a.e.N * 5 * unit.size)
            x = unit.unpack(raw.read(unit.size))
            if x[0] != x[8352]:
                raise ValueError("Duplicate changed")
            total += sum(z * z for z in x)
            shared += x[0] ** 2 + x[8352] ** 2
    for w in a.WIDTHS:
        blocks = a.owner(w).alloc.checked()[w]["keep"][a.e.N]
        if 0 not in blocks or 32 in blocks:
            raise ValueError("Unmatched copy")
    if not 0 < shared <= total or not math.isfinite(total):
        raise ValueError("Invalid energies")
    return shared / total


def geometry(ratio, error):
    if not math.isfinite(ratio + error) or ratio <= 0 or error < 0:
        raise ValueError("Missing movement")
    magnitude = math.sqrt(ratio)
    cosine = (1 + ratio - error) / (2 * magnitude)
    if abs(cosine) > 1.0000001:
        raise ValueError("Impossible distance")
    return magnitude, cosine


def native():
    doc = a.checked()
    sizes, values, errors, choices, vectors = [], [], [], [], []
    for w in a.WIDTHS:
        rec = doc["files"][a.key(w, a.BASE)]
        sizes.append(row(w, rec["widths"][2], rec["parameters"], rec["bytes"]))
        for m, v in doc["fit"][w].items():
            values.append(row(w, m, *(f"{u:.7g}" for u in v)))
        if not probe.marker(w).exists():
            continue
        result = probe.checked(w)
        block = result["summary"]
        target = block["outcomes"][probe.tap.FIRST][0]
        for m, err in zip(probe.CHECK, block["relative"][0], strict=True):
            amp, cos = geometry(block["outcomes"][m][0] / target, err)
            vectors.append(row(w, m, f"{amp:.6g}", f"{cos:.6g}"))
        for k, m in enumerate(probe.GOALS):
            z = block["relative"][k]
            errors.append(
                row(w, m, *(f"{v:.6g}" for v in z), f"{result['seconds']:.2f}")
            )
        for m, v in block["outcomes"].items():
            choices.append(row(w, m, f"{v[0]:.7g}", *v[1:9]))
    return [
        START
        + " [Exploratory transfer](ACTIVATIONS.md#does-the-first-token-edit-survive-removal-of-feed-forward-channels) keeps the output factors and the 3,072 residual channels. Each row describes a set of rank-four files with equal costs including the adapter. Width is the size inside the layer 2 feed-forward network.",
        "",
        *table("Allocation/Width/Parameters/Bytes", sizes, 1),
        f"Channels 0 and 8352 agreed on all 256 recorded first positions. Together they carried {100 * duplicates():.4f}% of the squared input to the layer 2 down projection. Every layout preserved the first and removed the second.",
        "",
        "First measure the adapter on the wider model's held-out inputs after masking deleted channels. Start slices the original direction. Plus supplies the missing mean response. Minus applies the reverse correction. The first two columns divide squared response and squared error by the wider first-token change. Spill compares the mean squared later response to that same reference and to the wider later change. Output factors are included.",
        "",
        *table("Allocation/Edit/First/Error/Spill vs first/Spill vs later", values, 2),
        "Next run each compact model on 256 diagnostic histories. Replace the layer 2 output in Hold with Early at either the first or all later positions. Compare the final normalized state of each weight edit with that transplant. Divide squared error by the transplant's squared movement. A smaller number is closer. Time covers the entire probe once per file including eight repeats.",
        "",
        *table("Allocation/Transplant/Start/Body/Plus/Minus/Seconds", errors, 2),
        "The next comparison separates size from direction. Treat the 256 final-state changes from Hold as a single vector. Compare its length and cosine with the first-token transplant. A perfect match has length ratio and cosine both equal to one.",
        "",
        *table("Allocation/Edit/Length ratio/Cosine", vectors, 2),
        "Movement and flips use Hold as reference. The next four columns count changed next tokens against the sliced search adapter, labeled restore, in groups of 64 histories. Right, lost and gained refer to the first tool choice. These are single tokens without a complete search.",
        "",
        *table(
            "Allocation/Condition/Movement/Flips/Prompt/Partial/End/Tool/Right/Lost/Gained",
            choices,
            2,
        ),
    ]


def survey():
    study = bridge.d.draw()
    bench = study.suite()
    inputs = bench.dataset()
    qs = inputs[0][0]
    draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
    gold = bridge.old.prior.earlier.split(bench.teacher(inputs), draws)
    return study, inputs, draws, gold


def outcome(k, h, g, base):
    return [
        len(h),
        len(h & g[k]),
        len(g[k] - h),
        len(h - g[k]),
        len(h - base[k]),
        len(base[k] - h),
        len((h - base[k]) & g[k]),
        len((base[k] - h) & g[k]),
    ]


def behavior():
    if not any(t.tool_marker(w, a.BASE).exists() for w in a.WIDTHS):
        return []
    import dense_report

    gold = dict(dense_report.teacher()[1])
    hits, costs = {}, []
    for w in a.WIDTHS:
        for m in (*t.EDITS, t.RELOAD):
            f = t.tool_marker(w, m)
            if not f.exists():
                continue
            hits[w, m] = t.tool_checked(w, m)
            data = read(f)["data"]
            seconds = sum(data[k]["seconds"] for k in ("first", "second"))
            costs.append(
                row(
                    w,
                    m,
                    "tools",
                    "—",
                    f"{sum(data['buffers'].values()):.2f}",
                    f"{seconds:.2f}",
                    "—",
                )
            )
    if any(t.marker(w, a.BASE).exists() for w in a.WIDTHS):
        _, inputs, draws, fresh = survey()
        gold.update(fresh)
        for w in a.WIDTHS:
            for m in t.BROAD:
                if not t.marker(w, m).exists():
                    continue
                _, runs, docs = t.runner().checked(w, m, inputs)
                scores, same, _ = bridge.old.audit.result(runs, docs, draws)
                hits[w, m].update(scores)
                for mode, doc in docs.items():
                    costs.append(
                        row(
                            w,
                            m,
                            mode,
                            "yes" if same else "no",
                            *bridge.old.prior.parallel.cost(doc),
                        )
                    )
    rows = [
        row(w, m, k, *outcome(k, h, gold, hits[w, a.BASE]))
        for (w, m), v in hits.items()
        for k, h in v.items()
    ]
    return [
        "Complete decisions use the same compact file with the search adapter as reference. Keep, miss and extra use the 120B teacher. T+ and T− restrict student gains and losses to teacher successes. Reload requires the same search and reading trajectories. The two reasoning orders require both responses in each pair to be correct twice.",
        "",
        *table("Allocation/Edit/Skill/Solved/Keep/Miss/Extra/Gain/Lost/T+/T−", rows, 3),
        "Buffer sums and measured times by test and order. Repeat checks agreement across orders.",
        "",
        *table("Allocation/Edit/Order/Repeat/MiB/Seconds/Tokens", costs, 4),
    ]


def deadlines():
    if not any(job.marker.exists() for job in list(stop.jobs())[1:]):
        return []
    study, inputs, draws, gold = survey()
    lines, changes, costs = [], [], []
    stages = []
    parents = {}
    for w in stop.j.WIDTHS:
        for m in stop.FILES:
            available = [k for k in stop.BUDGETS if stop.marker(k, w, m).exists()]
            if not available:
                continue
            if m == stop.j.RESTORE:
                _, runs, docs = study.runner().checked(stop.d.KEY, w, inputs)
            else:
                _, runs, docs = stop.b.runner().checked(w, m, inputs)
            base, _, _ = bridge.old.audit.result(runs, docs, draws)
            pairs = replay.paired(docs.values())
            for k in available:
                _, runs, short = stop.runner(k).checked(w, m, inputs)
                scores, same, _ = bridge.old.audit.result(runs, short, draws)
                stages.extend(
                    replay.games(w, f"{m} {k}", inputs[0][1], runs, parents.get((m, k)))
                )
                if w == stop.j.WIDE:
                    parents[m, k] = runs
                done, new, total = replay.budget(replay.paired(short.values()), k)
                _, clipped, _ = replay.budget(pairs, k)
                if scores["unaided"] != new:
                    raise ValueError("Mismatched deadlines")
                lines.append(
                    row(
                        w,
                        m,
                        k,
                        len(done),
                        len(new),
                        len(new & gold["unaided"]),
                        len(clipped & gold["unaided"]),
                        len(new - clipped),
                        len(clipped - new),
                        total // 2 if total % 2 == 0 else total / 2,
                    )
                )
                changes.extend(
                    row(w, m, k, key, *outcome(key, h, gold, base))
                    for key, h in scores.items()
                )
                for mode, doc in short.items():
                    costs.append(
                        row(
                            w,
                            m,
                            k,
                            mode,
                            "yes" if same else "no",
                            *bridge.old.prior.parallel.cost(doc),
                        )
                    )
    return [
        "**Can an earlier answer window recover decisions before the deadline?** [Controller comparison](ACTIVATIONS.md#how-much-time-does-joint-need-before-it-can-give-a-useful-answer) reserves the final 24 tokens and the same three-token transition. Keep and clip count the full teacher's unaided successes retained by the new controller or by truncating the original replies. Gains and losses compare with truncation on all 96 pairs. Tokens cover unaided questions per order.",
        "",
        *table(
            "Width/Edit/Limit/Finished/Solved/Keep/Clip/Gained/Lost/Tokens", lines, 2
        ),
        "Compare each shortened file with itself at 768 tokens. Keep, miss and extra use the full-budget teacher. T+ and T− restrict the gains and losses to teacher successes. A 768 row requires an exact response replay.",
        "",
        *table(
            "Width/Edit/Limit/Skill/Solved/Keep/Miss/Extra/Gain/Lost/T+/T−", changes, 4
        ),
        "Both orders include all prompts and games. Repeat checks agreement across orders. Buffer sums are reported by the runtime.",
        "",
        *table("Width/Edit/Limit/Order/Repeat/MiB/Seconds/Tokens", costs, 5),
        *replay.game_table(stages),
    ]


def report():
    return [
        *replay.report(),
        *(native() + behavior() if a.DONE.exists() else []),
        *deadlines(),
    ]
