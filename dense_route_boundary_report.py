"""Test whether activations sort by content or by the last control tokens."""

import math
from collections import defaultdict

import dense_route_boundary as v
from dense_channel_report import table
from followups import row

START = "**Does changing the work boundary reverse the layer 2 result?**"
COLS = (
    ("Last", 1, 5),
    ("Sample", 2, 6),
    ("All later", 3, 7),
    ("Final state", 8, 10),
    ("Logits", 9, 11),
)
# The frozen native driver names the two control slots in reverse. The actual
# adapters and record keys both follow the deployment order. Use those names.
CONTROLS = (v.a.SHUFFLE, v.a.CENTER)
MEASURE = (v.FIT, *CONTROLS, v.LAST)
DIRECT = (v.JOINT, v.SEARCH, v.REST, v.LAST, v.FIT, *CONTROLS)
WORK = ("work", "logic", "partial", "complete")


def ratio(records, arm, left, right, work):
    target = left if work else right
    scale = sum(z[v.REST][left] for z in records)
    err = sum(z[arm][target] for z in records)
    if scale <= 0 or not math.isfinite(err):
        raise ValueError("Unidentified intervention")
    return err / scale


def projection(items, arm, i, j, work):
    # For one history, recover the projection on S-J from squared
    # distances to J and S. Pool energies only after each projection.
    mass, progress, target, along, across = 0.0, 0.0, 0.0, 0.0, 0.0
    for item in items:
        span = item[v.REST][i]
        left, right = item[arm][i], item[arm][j]
        if span <= 0:
            raise ValueError("No endpoint contrast in a history")
        x = (span + left - right) / (2 * span)
        residual = left - span * x * x
        if residual < -1e-9 * max(span, left, right):
            raise ValueError("Inconsistent endpoint distances")
        mass += span
        progress += x * span
        target += left if work else right
        along += span * (x - (0 if work else 1)) ** 2
        across += max(0, residual)
    if mass <= 0 or not math.isclose(
        target, along + across, rel_tol=1e-8, abs_tol=1e-12
    ):
        raise ValueError("Inconsistent error decomposition")
    return (
        progress / mass,
        along / mass,
        across / mass,
        across / target if target else None,
    )


def stats(items, work):
    errors = {k: [ratio(items, k, i, j, work) for _, i, j in COLS] for k in MEASURE}
    changed = {m: sum(z[m][-1] != z[v.JOINT][-1] for z in items) for m in DIRECT}
    ok = all(
        errors[v.FIT][index] < errors[m][index] for m in CONTROLS for index in (2, 3)
    )
    return errors, changed, ok


def transitions(pairs, i, j):
    def direction(z):
        a, b = z[v.FIT][i], z[v.FIT][j]
        return (a > b) - (a < b)

    counts = [0] * 5
    for a, b in pairs:
        key = direction(a), direction(b)
        counts[{(-1, -1): 0, (-1, 1): 1, (1, -1): 2, (1, 1): 3}.get(key, 4)] += 1
    return counts


def paired(group):
    data = {}
    for index, _, rec in group:
        if index in data:
            raise ValueError("Repeated pair")
        data[index] = rec
    return data


def contrast(left, right):
    a, b = paired(left), paired(right)
    if not a or a.keys() != b.keys():
        raise ValueError("Missing ending")
    return [(z, b[i]) for i, z in a.items()]


def decisions(items):
    if any(gold < 0 for _, gold, _ in items):
        raise ValueError("No decision labels")
    hits = {m: {j for j, gold, z in items if z[m][-1] == gold} for m in DIRECT}
    before = hits[v.JOINT]
    return {
        m: [
            len(k),
            len(k - before),
            len(before - k),
            sum(z[m][-1] != z[v.JOINT][-1] for _, _, z in items),
        ]
        for m, k in hits.items()
    }


def metrics(labels, records):
    groups = defaultdict(list)
    for (domain, index, ending, gold), rec in zip(labels, records, strict=True):
        groups[domain, ending].append((index, gold, rec))
    energy = {}
    channel = {}
    scores = {}
    for (domain, mode), items in groups.items():
        z = [entry for _, _, entry in items]
        work = domain in WORK
        values, changed, ok = stats(z, work)
        energy[domain, mode] = len(items), values, changed, ok
        if domain in ("logic", "cards") and mode == "direct":
            scores[domain] = decisions(items)
        if domain in ("work", "tool", "logic", "cards") and mode == "open":
            pairs = contrast(items, groups[domain, "direct"])
            channel[domain] = {name: transitions(pairs, i, j) for name, i, j in COLS}
    return energy, channel, scores


def report():
    panels, local, swaps, behavior = [], [], [], []
    directions = []
    for group in v.PANELS:
        for w in (v.a.NARROW, v.a.WIDE):
            if not v.marker(w, group).is_file():
                continue
            labels, records, seconds = v.checked(w, group)
            energy, change, hits = metrics(labels, records)
            histories = defaultdict(list)
            for (task, _, mode, _), record in zip(labels, records, strict=True):
                histories[task, mode].append(record)
            for (task, mode), items in histories.items():
                for space, i, j in COLS[2:]:
                    for arm in (v.FIT, *CONTROLS):
                        pos, along, across, share = projection(
                            items, arm, i, j, task in WORK
                        )
                        directions.append(
                            row(
                                group,
                                w,
                                task,
                                mode,
                                space,
                                arm,
                                f"{pos:.6g}",
                                f"{along:.6g}",
                                f"{across:.6g}",
                                "—" if share is None else f"{100 * share:.3f}",
                            )
                        )
            valid = [
                ok
                for (k, _), (_, _, _, ok) in energy.items()
                if k not in ("partial", "complete")
            ]
            start = sum(r[v.FIT][0] for r in records) / sum(
                r[v.SEARCH][0] for r in records
            )
            panels.append(
                row(
                    group,
                    w,
                    len(labels),
                    len(v.repeats(len(labels))),
                    f"{seconds:.2f}",
                    f"{start:.5g}",
                    sum(valid),
                    len(valid),
                )
            )
            for (domain, mode), (n, values, changed, ok) in energy.items():
                for name, err in values.items():
                    local.append(
                        row(
                            group,
                            w,
                            domain,
                            mode,
                            name,
                            n,
                            *(f"{z:.6g}" for z in err),
                            changed[name],
                            "yes"
                            if name == v.FIT and ok
                            else "no"
                            if name == v.FIT
                            else "—",
                        )
                    )
            for domain, axes in change.items():
                for name, shifts in axes.items():
                    swaps.append(row(w, domain, name, *shifts))
            for domain, data in hits.items():
                for name, rowvalues in data.items():
                    behavior.append(
                        row(w, domain, name, energy[domain, "direct"][0], *rowvalues)
                    )
    if not panels:
        return []
    return [
        START
        + " [Paired intervention](ACTIVATIONS.md#does-layer-2-distinguish-the-task-or-its-ending). Parent uses 3.25B and Drift 2.98B. Both start from Joint. Only the layer 2 input rows differ in the donor, which uses the corresponding search rows. Restoring all layer outputs at that site reproduced the donor's final state and every logit. Restoring Joint after the weight edits reproduced the original. Seconds include duplicates but exclude the separate pilot. Start is squared displacement of the fitted start relative to the donor change. Passed counts task and ending combinations beating both controls on all later positions and on the final normalized state.",
        "",
        *table("Panel/Width/Histories/Repeated/Seconds/Start/Passed/Tested", panels, 2),
        "The two prompts in a pair differ by three closing tokens. Count which state was closer to the fit with work open, then with work closed. J means the unmodified Joint. S means inserting the donor after the start. J to S follows the ending. J to J or S to S stays on one side. Ties include equality in either prompt.",
        "",
        *table("Width/Task/Measurement/J to J/J to S/S to J/S to S/Ties", swaps, 3),
        "Work, logic, partial and complete target Joint. Tool and cards target the search rows after the shared start. Use squared distances divided by the distance between the two states, summing before division. Sample uses half the last position and one eighth for each of four earlier non-start positions. All later weights every non-start position equally within a history. Final state and logits measure downstream error. Last replaces the final position only. Changed counts unrestricted first choices different from Joint.",
        "",
        *table(
            "Panel/Width/Task/Ending/Edit/N/Last/Sample/All later/Final state/Logits/Changed/Pass",
            local,
            5,
        ),
        "Exploratory analysis. For each history, project the fitted response onto the line from Joint (0) to the later-position intervention (1). Position averages those projections with weight proportional to squared endpoint distance. Along and across split total relative squared error into components parallel and perpendicular to this line, projecting each history separately before adding energies. Across % is the share of target error perpendicular to the line. This share is undefined at zero error. The quantities describe geometry at the measured layer and do not predict the effect of a new weight change.",
        "",
        *table(
            "Panel/Width/Task/Ending/Space/Edit/Position/Along/Across/Across %",
            directions,
            6,
        ),
        *(
            [
                "Direct endings only. Correct counts the unrestricted first token matching the required choice or tool. A correct tool name need not lead to a successful lookup. Later inserts every donor position after the start. Donor also changes the start.",
                "",
                *table("Width/Task/Edit/N/Correct/Gained/Lost/Changed", behavior, 3),
            ]
            if behavior
            else []
        ),
    ]
