"""Report sub-block selection, decoded activation effects and autonomous tests."""

from statistics import mean

import dense_scale_pairs as pairs
import dense_tile_lookup_report as lookups
import dense_tile_mixed as mix
import dense_tile_response_report as responses
import dense_tile_tail as tail
import dense_tile_trace as trace
import dense_tile_trial as t
from followups import row
from width_study import read

b, m, v, h = t.b, t.m, t.v, t.h


def projected(rows):
    means = {
        arm: [mean(z[arm][step][j] for z in rows) for step in range(3) for j in (0, 1)]
        for arm in t.check.ORDER
    }
    wins = {
        arm: sum(z[m.PAIR][1][1] < z[arm][1][1] for z in rows)
        for arm in t.check.ORDER
        if arm != m.PAIR
    }
    passed = all(means[m.PAIR][3] < means[k][3] and n >= 14 for k, n in wins.items())
    return means, wins, passed


def projection_report():
    if not t.check.DONE.exists():
        return []
    rows = t.check.checked()
    means, wins, passed = projected(rows)
    return [
        "### Did the smaller groups preserve changes to the computation?",
        "",
        "Each layer receives the same 256 activation vectors outside the fit. We apply the wider down matrix, the exact retained columns before rounding, and the independently decoded export. The error is squared output distance divided by squared reference norm. We average the four views equally and then average across layers. Level measures individual outputs. Change measures the difference within a matched pair. Packing compares the export with the same selection before rounding. Its error can interact with the error from selection.",
        "",
        "| Method | Level before | Change before | Level saved | Change saved | Level packing | Change packing | Pair lower /26 |",
        "|---|" + "---:|" * 7,
        *(
            row(k, *(f"{z:.7f}" for z in vals), wins.get(k, "—"))
            for k, vals in means.items()
        ),
        "",
        "The prediction "
        + ("passed" if passed else "failed")
        + ". Pair must have a smaller saved change error on average and in at least 14 layers against each comparison. This test holds inputs fixed. Independent generation includes the effects of earlier edits on later layers.",
        "",
        "| Layer | Local change | Pair change | Level change | Shift change |",
        "|---:|" + "---:|" * 4,
        *(
            row(i, *(f"{z[k][1][1]:.7f}" for k in t.check.ORDER))
            for i, z in enumerate(rows)
        ),
        "",
    ]


def propagated():
    if not trace.marker(t.BASE).exists():
        return []
    layers = {
        k: trace.checked(k)["errors"] for k in trace.ORDER if trace.marker(k).exists()
    }
    rows = [
        row(key, *(f"{value:.6f}" for pair in vals for value in pair))
        for key, vals in layers.items()
        if key != trace.WIDE
    ]
    conclusion = []
    if t.RESET in layers:
        best = all(
            layers[m.PAIR][-2][1] < layers[z][-2][1] for z in (t.BASE, m.LEVEL, m.SHIFT)
        )
        conclusion = [
            "The layer 25 prediction "
            + ("passed." if best else "failed.")
            + " Reloading Local after all three edited files reproduced every recorded state and output statistic.",
            "",
        ]
    return [
        "### Did the selection preserve changes through the full model?",
        "",
        "In the [full network check](ACTIVATIONS.md#does-the-better-projection-survive-the-rest-of-the-network) each model starts from the same 256 token sequences and computes all its own activations. There are no adapters. Each launch includes four exact repeats. State and Change are normalized squared errors against the unadapted wider model at the last prompt position. The primary comparison is Change after layer 25 before normalization. Norm is the state after final normalization.",
        "",
        "| Method | State 2 | Change 2 | State 9 | Change 9 | State 17 | Change 17 | State 25 | Change 25 | State norm | Change norm |",
        "|---|" + "---:|" * 10,
        *rows,
        "",
        *conclusion,
    ]


def tail_report():
    if not tail.READY.exists():
        return []
    parts = tail.checked()["terms"]
    summary, tests = [], []
    base = trace.checked(t.BASE)["errors"][-2][1]
    for k, data in parts.items():
        amounts = list(map(mean, data))
        summary.append(
            row(
                k,
                *(
                    f"{x:+.6f}"
                    for x in (
                        *map(sum, zip(*data, strict=True)),
                        sum(amounts[:48]),
                        sum(amounts[48:50]),
                        sum(amounts[50:]),
                        sum(amounts),
                    )
                ),
            )
        )
        keys = [k + suffix for suffix in ("-early", "-late")]
        if not all(tail.marker(key).exists() for key in keys):
            continue
        early, late = [tail.verified(key)["errors"] for key in keys]
        both = trace.checked(k)["errors"][-2][1]
        tests.append(
            row(
                k,
                *(
                    f"{x:.6f}"
                    for x in (
                        base,
                        early[0],
                        late[0],
                        both,
                        late[0] - base,
                        both - early[0],
                        both - early[0] - late[0] + base,
                        early[1],
                        late[1],
                    )
                ),
            )
        )
    lines = [
        "### Where did the additional error appear?",
        "",
        "The [decomposition and weight exchanges](ACTIVATIONS.md#did-the-last-two-feed-forward-edits-cause-the-extra-error) compare each selection to Local. Negative numbers mean improvement. The first four columns are changes in the layer 25 error for each type of prompt. Their mean is the total. The next three columns split that same total across layers. This accounts for where discrepancies appear in the computation. Earlier edits can cause discrepancies downstream.",
        "",
        "| Method | Start | Halfway | Final work | Tools | Layers 0–23 | Layer 24 | Layer 25 | Total |",
        "|---|" + "---:|" * 8,
        *summary,
        "",
    ]
    if tests:
        lines.extend(
            [
                "### Did exchanging the last two feed-forward layers reverse the error?",
                "",
                "Early changes only layers 0 through 23. Late changes only layers 24 and 25. Both applies the full ranking. Each effect is the change in error from adding the late edits to the indicated starting file. Interaction is the difference between those effects. The prediction requires both effects to be positive for Pair and Shift. Norm uses the final normalized state. Each exchange preserved all recorded states up to the first exchanged projection. Reversing it restored the exact file.",
                "",
                "| Method | Local | Early | Late | Both | Effect on Local | Effect on Early | Interaction | Early norm | Late norm |",
                "|---|" + "---:|" * 9,
                *tests,
                "",
            ]
        )
    return lines


def compare(gold, before, now):
    return (
        len(now),
        len(gold),
        len(now & gold),
        len(gold - now),
        len(now - gold),
        len((now - before) & gold),
        len((before - now) & gold),
    )


def deployment(mode, teachers, *, assembled=False):
    trial = mix if assembled else t
    if not trial.marker(trial.ORDER[0], mode).exists():
        return []
    tool = mode == v.TOOLS
    panel = None if tool else h.dataset()
    ref = teachers()[1] if tool else h.checked(h.TEACHER, panel)
    if tool:
        catalog = read(pairs.g.h.x.h.SNAPSHOT)
        panels = {k: pairs.keys(k, catalog) for k in pairs.TESTS}
        wider = t.t.checked(t.i.c.PARENT, "direct")
        adapted = v.checked(b.p.BASE, mode)
    else:
        wider = h.checked(t.i.c.PARENT, panel)
        questions = panel[0][0]
        draws = [
            {q.uid.rsplit("-", 1)[0] for q in questions[j : j + 112]} for j in (0, 112)
        ]
        if any(len(d) != 56 for d in draws) or draws[0] & draws[1]:
            raise ValueError("Overlapping reasoning tasks")

    def groups(scores):
        if tool:
            return {
                key: items
                for task in panels
                for key, items in (
                    (task, scores[task]),
                    (task + " pairs", pairs.paired(panels[task], scores[task])),
                )
            }
        return {
            **scores,
            **{f"draw {j}": d & scores["unaided"] for j, d in enumerate(draws, 1)},
        }

    gold = groups(ref)
    files = {
        t.BASE: t,
        **{k: trial for k in trial.ORDER if trial.marker(k, mode).exists()},
    }
    measured = {
        key: groups(study.checked(key, mode, inputs=panel))
        for key, study in files.items()
    }
    start = measured[t.BASE]
    rows, costs = [], []
    refs = {"Wider": groups(wider)}
    if tool:
        refs["Wider with adapter"] = groups(adapted)
    for key, scores in {**refs, **measured}.items():
        for name in gold:
            rows.append(row(key, name, *compare(gold[name], start[name], scores[name])))
        if key in refs:
            continue
        doc = read(files[key].marker(key, mode))
        info = doc["data"] if tool else doc
        seconds = (
            sum(info[k]["seconds"] for k in ("first", "second"))
            if tool
            else sum(dt for dt, _ in info["calls"])
        )
        costs.append(
            row(key, f"{sum(info['buffers'].values()):,.2f}", f"{seconds:.2f}")
        )
    subject = "the assembled files" if assembled else "sixteen-channel moves"
    task = "tool decisions" if tool else "independent reasoning"
    openings = []
    if tool and assembled:
        starts = {}
        first = []
        for key, study in files.items():
            good, stats = lookups.openings(
                study.marker(key, mode), measured[key], panels
            )
            starts[key] = good
            first.append(
                row(
                    key,
                    len(good),
                    stats[5],
                    stats[6],
                    *lookups.changes(starts[t.BASE], good),
                )
            )
        openings = [
            "Correct starts require the source and key in the right order. Paired requires both directions. Extra counts lookups when supplied evidence sufficed. Changes compare starts to Local.",
            "",
            "| File | Correct /192 | Paired /96 | Extra /48 | Gained | Lost | Net |",
            "|---|" + "---:|" * 6,
            *first,
            "",
        ]
    return [
        f"### Could {subject} preserve {task}?",
        "",
        "All small files use 24 tokens per action and the 120B teacher has up to 768. There are 192 independent searches and 48 readings. A pair needs both opposite verdicts with correct actions and citations. The wider model is measured with and without its separate search adapter."
        if tool
        else "All files receive the same 768 tokens per turn. The two draws cover 96 unaided pairs in six skills. Evidence covers 16 pairs and games covers 24 interactions. All students run without an adapter.",
        "",
        "Kept, Missed and Extra compare with the teacher. Gained and Lost count changes among teacher successes relative to the original Local file. Reopening Local requires all original outputs to match.",
        "",
        "| Method | Test | Solved | Teacher | Kept | Missed | Extra | Gained | Lost |",
        "|---|---|" + "---:|" * 7,
        *rows,
        "",
        "These are reported server buffers and total generation time on this panel.",
        "",
        "| Method | MiB | Seconds |",
        "|---|---:|---:|",
        *costs,
        "",
        *openings,
    ]


def assembly(teachers):
    x = mix.x
    if not x.DONE.exists():
        return []
    doc = x.verified()
    choices = doc["choices"]
    rows = []
    for k in x.ORDER:
        selected = choices[k]
        scores = [z[choice] for z, choice in zip(doc["rows"], selected, strict=True)]
        rows.append(
            row(
                k,
                *(selected.count(option) for option in mix.i.SMALL),
                *(f"{mean(v):.6f}" for v in zip(*scores, strict=True)),
            )
        )
    labels = [
        "### Which weights best compensated for the incoming state?",
        "",
        "The [selection experiment](ACTIVATIONS.md#can-we-choose-weights-that-correct-an-incoming-error) used 512 calibration histories with no adapter. All four options saw the same Local input at each site. Correct selects the closest residual after the branch. Branch selects the closest feed-forward output alone. Rotate shifts the Correct choices by thirteen layers. Each file has 2,631,564,288 parameters and 1,258,392,480 bytes. All three are distinct. We checked every copied range and restored the Local hash by reversing the exchanges.",
        "",
        "The first four columns count selected layers. Errors are averages across layers in the calibration intervention, normalized by the wider branch output in each view. Change compares matched differences. The assembled files can produce different inputs when deployed.",
        "",
        "| Rule | Local | Pair | Level | Shift | Residual | Residual change | Branch | Branch change |",
        "|---|" + "---:|" * 8,
        *rows,
        "",
        "| Layer | Correct | Branch | Rotate |",
        "|---:|---|---|---|",
        *(row(j, *(choices[k][j] for k in x.ORDER)) for j in range(26)),
        "",
    ]
    if mix.marker(x.CORRECT, mix.TRACE).exists():
        curves = {t.BASE: trace.checked(t.BASE)["errors"]}
        curves.update(
            {
                k: mix.checked(k, mix.TRACE)["errors"]
                for k in mix.ORDER
                if mix.marker(k, mix.TRACE).exists()
            }
        )
        labels.extend(
            [
                "### Did correcting the incoming state improve the assembled model?",
                "",
                "Here each file computes its own inputs on the other 256 histories. We compare changes against the wider student. The prediction requires the lowest error after layer 25 for Correct. Norm is the result after final normalization. Restore requires an exact replay of Local.",
                "",
                "| File | Layer 2 | Layer 9 | Layer 17 | Layer 25 | Norm |",
                "|---|" + "---:|" * 5,
                *(
                    row(k, *(f"{delta:.6f}" for _, delta in values))
                    for k, values in curves.items()
                ),
                "",
            ]
        )
        if mix.RESET in curves:
            passed = all(
                curves[x.CORRECT][3][1] < curves[z][3][1]
                for z in (t.BASE, x.BRANCH, x.ROTATE)
            )
            labels.extend(
                [
                    "The prediction "
                    + ("passed." if passed else "failed.")
                    + " Reopening Local reproduced all traces.",
                    "",
                ]
            )
    return [
        *labels,
        *deployment(v.TOOLS, teachers, assembled=True),
        *deployment(v.THINK, teachers, assembled=True),
    ]


def report(teachers):
    if not b.DONE.exists():
        return []
    layers = b.files()["layers"]
    moved = sum(z[m.PAIR]["moved"] for z in layers)
    rows = []
    for k in m.ARMS:
        clipped = sum(z[k]["clipped"] for z in layers)
        shared = sum(
            len(set(z[k]["units"]) & set(z[m.PAIR]["units"]) - set(z[t.BASE]))
            for z in layers
        )
        rows.append(
            row(
                k,
                f"{moved:,}",
                f"{16 * moved:,}",
                f"{shared:,}",
                f"{clipped:,}",
                f"{100 * clipped / (moved * b.f.HIDDEN):.2f}%",
            )
        )
    return [
        "### Can we replace sixteen channels without changing their neighbors?",
        "",
        "The [smaller exchange experiment](ACTIVATIONS.md#can-we-move-sixteen-channels-at-a-time-without-disturbing-their-neighbors) starts with Local. It kept 23 blocks of 256 per feed-forward layer. We ranked units of 16 channels from the wider model. Pair uses the change in activation under matched changes in the input. Level uses activation strength. Shift pairs each left side with an unrelated right side. Each score includes squared output column norm. The 512 inputs used for ranking were recorded with the wider model's search adapter active. We use its unadapted projection weights and export standalone files.",
        "",
        "The three methods move the same number of units in each layer. Shared counts newly retained units also selected by Pair. We copy the incoming rows and the original three-bit integers for outgoing weights. Each output row keeps its outer scale. Clipped counts moved steps outside the representable range after rounding, including nonzero steps with a zero host scale. The denominator is the number of moved units times 3,072 rows.",
        "",
        "| Method | Units moved | Channels moved | Shared | Clipped | Fraction |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Every compact file has 2,631,564,288 parameters and 1,258,392,480 bytes. The wider file has 3,244,981,248 parameters and 1,521,970,080 bytes. The experiment changes which channels survive at fixed cost. Reversing all exchanges restored the original projection bytes. The full headers, unchanged tensors and decoded moved weights were checked after reloading.",
        "",
        *projection_report(),
        *propagated(),
        *tail_report(),
        *deployment(v.TOOLS, teachers),
        *lookups.report(teachers),
        *responses.report(),
        *assembly(teachers),
        *deployment(v.THINK, teachers),
    ]
