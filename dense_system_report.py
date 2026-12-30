"""Aggregate system-only state interventions and their autonomous consequences."""

from statistics import mean

import dense_fresh_report as fresh
import dense_parallel_report as parallel
import dense_request_order_report as earlier
import dense_system_check as audit
import dense_system_trial as t
from followups import row
from width_study import read

s, d, p, b = t.s, t.d, t.p, t.b
TITLE = "### Does a saved system message protect the smaller model?"


def summary(rows):
    return mean(z[0] for z in rows), mean(z[1] for z in rows), sum(z[2] for z in rows)


def effects(data):
    for k, mode, *_ in d.comparisons():
        entries = data[k][mode]
        h, e, n = summary(entries)
        yield row(k, mode, f"{h:.6f}", f"{e:.6f}", n, *(f"{z[1]:.5f}" for z in entries))


def verdicts(data):
    for k in s.LAYOUTS[1:]:
        summaries = {arm: summary(rows) for arm, rows in data[k].items()}
        a, z = summaries[s.SELF], summaries[s.DONOR]
        order = []
        for j in (0, 1):
            keys, vals = summaries[s.KEYS][j], summaries[s.VALUES][j]
            order.append("keys" if keys < vals else "values" if vals < keys else "tie")
        yield row(
            k,
            *(f"{z[j] - a[j]:+.6f}" for j in (0, 1)),
            "yes" if z[0] < a[0] and z[1] < a[1] else "no",
            *order,
        )


def probe():
    data = d.scores()
    for k in s.LAYOUTS:
        d.checked(k)
    return [
        "Use the 256 earlier diagnostic histories. We measure all 131,072 next-token probabilities after giving each file the same text. Distance is the mean squared Hellinger distance. Change error compares the difference between the square roots of the two probability vectors in each matched pair. Divide summed squared error by the corresponding reference energy within each stage. The two means weight all four stages equally. Lower is better. Flips counts different winning tokens.",
        "",
        "Split compares a model using its own stored system message to itself reading the entire input together. All other rows compare a narrower model against the wider Dual file with both inputs split. Self uses the narrower model's own prefix. Donor substitutes the entire wider prefix. Keys and Values transfer only that component. First transfers both components at the first token only. Rest transfers both at every other prefix position. Restoring the original state reproduced every measured logit exactly.",
        "",
        "The last four columns show change error before, midway through and after supplied reasoning, then on tool decisions. The reasoning stages reuse the same 32 pairs. The tool stage uses eight related groups of histories. None of these are independent full searches.",
        "",
        "| Layout | State | Distance | Change error | Flips /256 | Begin | Middle | End | Tools |",
        "|---|---|" + "---:|" * 7,
        *effects(data),
        "",
        "Subtract the narrower model's own score from the donor score. The prediction requires both differences to be negative in both layouts. The last two columns compare transferring keys alone with transferring values alone. A win here can occur even when both are worse than the narrower model's own prefix.",
        "",
        "| Layout | Distance difference | Change difference | Both lower | Lower distance | Lower change error |",
        "|---|---:|---:|---|---|---|",
        *verdicts(data),
        "",
    ]


def influence(info):
    sensitivity, joint, storage, peaks = [], [], [], []
    for k, rec in info.items():
        h, e = rec["ranges"]
        sensitivity.append(row(k, *(f"{n:+.6f}" for n in (*h, *e)), rec["wins"]))
        for (x, y), series in zip(audit.PARTS, rec["ratios"], strict=True):
            for view, (a, z, both) in zip(
                ("responses", "differences"), series, strict=True
            ):
                joint.append(
                    row(
                        k,
                        view,
                        x,
                        y,
                        f"{a:.6f}",
                        f"{z:.6f}",
                        f"{both:.6f}",
                        "yes" if both < min(1, a, z) else "no",
                    )
                )
        for arm in (s.DONOR, *s.PARTS):
            copied, changed = rec["bytes"][arm]
            storage.append(row(k, arm, f"{copied:,}", f"{changed:,}"))
        for arm in (s.KEYS, s.VALUES):
            errs = rec["relative"][arm]
            peaks.append(row(k, arm, errs.index(max(errs)), f"{max(errs):.5f}"))
    return [
        "The [sensitivity check](ACTIVATIONS.md#does-the-effect-depend-on-a-single-problem-or-source-topic) omits one reasoning pair at all stages or one source topic including both directions of comparison. Each entry is the smallest or largest change in error after transferring the whole prefix across those 36 omissions. Negative values favor the transplant. The last column counts how often both errors fell. The omissions overlap.",
        "",
        "| Layout | Low distance change | High distance change | Low change error difference | High change error difference | Both lower /36 |",
        "|---|---:|---:|---:|---:|---:|",
        *sensitivity,
        "",
        "Predict the joint shift in square roots of probabilities using each measured component alone or their sum. Repeat for differences within matched prompts. Entries are ratios of total squared prediction error to the error of predicting no shift. Zero would be exact. A sum has to beat 1 and both single components. Good prediction of a shift can coexist with worse accuracy.",
        "",
        "| Layout | Test | A | B | A alone | B alone | A + B | Sum wins |",
        "|---|---|---|---|---:|---:|---:|---|",
        *joint,
        "",
        "Count all key and value bytes covered by the intervention, then count individual bytes that differ. Each measured cache includes all the other fields. These counts do not establish any file savings.",
        "",
        "| Layout | State | Bytes covered | Bytes changed |",
        "|---|---|---:|---:|",
        *storage,
        "",
        "Layer zero agreed exactly in every case. For each later layer we summed the squared differences across the three system messages and divided by the corresponding sum of squares for the wider state. The table gives the largest ratio. A large discrepancy by itself does not tell us which layer to edit.",
        "",
        "| Layout | Component | Layer | Largest relative squared difference |",
        "|---|---|---:|---:|",
        *peaks,
        "",
    ]


def autonomous():
    ready = [x for x in t.STUDIES if t.marker(*x).is_file()]
    if not ready:
        return []
    panel = p.h.dataset()
    qs = panel[0][0]
    draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
    gold = earlier.split(p.h.checked(p.h.TEACHER, panel), draws)
    outcomes, checks, costs, lines = {}, [], [], []
    for k, mode in ready:
        cfg, runs, records = t.checked(k, mode, panel)
        left, right = p.ORDERS
        gaps = parallel.compare(runs[left], runs[right], records[right]["divergence"])
        checks.append(row(k, mode, gaps[0], *gaps[3:]))
        for order in p.ORDERS:
            costs.append(
                row(k, mode, order, f"{cfg['bytes']:,}", *parallel.cost(records[order]))
            )
        outcomes[k, mode] = earlier.split(
            {
                skill: runs[left][0][skill] & runs[right][0][skill]
                for skill in gold
                if skill not in ("draw 1", "draw 2")
            },
            draws,
        )
        if mode == s.DONOR:
            for skill in fresh.SKILLS:
                lines.append(
                    row(
                        k,
                        skill,
                        *earlier.change(
                            gold[skill],
                            outcomes[k, s.SELF][skill],
                            outcomes[k, s.DONOR][skill],
                        ),
                    )
                )
    return [
        "On the development questions and games each file generated its own work for up to 768 tokens. Both orders compared the same intervention. Path differences count questions where generated tokens or stopping choices differed. Records also compare exact answer text, length and stopping state. Games compare recorded moves and final outcomes.",
        "",
        "| Layout | State | Paths /224 | Answers /224 | Records /224 | Games /24 |",
        "|---|---|---:|---:|---:|---:|",
        *checks,
        "",
        "Compare the two saved states on identical weights. Credit a success once if repeated in both orders. Kept and Missed count 120B teacher successes. Gained and Lost are changes among teacher successes, and Changed counts all differences. Each of the two draws has 48 unaided pairs. Evidence has 16 pairs across both. Games has 24 trials.",
        "",
        "| Layout | Test | Self | Donor | Teacher | Kept | Missed | Gained | Lost | Changed |",
        "|---|---|" + "---:|" * 8,
        *lines,
        "",
        "Include the model, adapter and all three stored prefixes in file size. GPU buffers cover the model, adapter, compute and cache. The serialized prefixes also occupy host memory. Seconds cover generation calls with prefix insertion and exclude startup. Response tokens exclude padding.",
        "",
        "| Layout | State | Order | Bytes | GPU buffers MiB | Seconds | Tokens |",
        "|---|---|---|---:|---:|---:|---:|",
        *costs,
        "",
    ]


def report():
    if not s.READY.is_file():
        return []
    lines = [
        TITLE,
        "",
        "We [registered a test](ACTIVATIONS.md#does-compression-damage-the-shared-instructions-before-the-question-arrives) of how much damage happened before the model saw any question. The wider Dual file supplies only the keys and values for the shared instructions up to the opening user delimiter. They span 139 reasoning tokens, 134 tool tokens and 165 game tokens. No question, evidence, work or answer is part of the stored prefix. The narrower model processes the rest with its own weights. This only applies when the system message matches exactly.",
        "",
    ]
    inventory = []
    for k in s.LAYOUTS:
        if not s.marker(k).is_file():
            continue
        rec = read(s.marker(k))
        sizes = sum(a.stat().st_size for a in s.files(k)[0])
        if rec["digest"] != s.digest(rec["data"]) or rec["config"] != s.config(k):
            raise ValueError("Different bank")
        n = rec["data"]["bytes"]
        if (
            n != s.state(k, s.SELF).stat().st_size
            or s.checksum(s.state(k, s.SELF)) != rec["data"]["states"][s.SELF]
        ):
            raise ValueError("Wrong size or cache digest")
        count = (b.t.c.d.PARAMS if k == s.WIDE else b.t.a.p.PARAMS) + b.t.t.fit.count(k)
        inventory.append(row(k, f"{count:,}", f"{sizes:,}", f"{n:,}", f"{sizes + n:,}"))
    if inventory:
        lines.extend(
            [
                "Each cache passed an exact write and reload check. The parameter count includes the adapter. The prefix bytes include system token IDs, state metadata and the three sets of keys and values. Using the donor requires only one set of prefixes on the recipient. The wider weights are unnecessary at inference.",
                "",
                "| Layout | Parameters | Weights and adapter bytes | Prefix bytes | Total bytes |",
                "|---|---:|---:|---:|---:|",
                *inventory,
                "",
            ]
        )
    if d.SCORE.is_file():
        lines.extend(probe())
    if audit.DONE.is_file():
        lines.extend(influence(audit.checked()))
    return [*lines, *autonomous()]
