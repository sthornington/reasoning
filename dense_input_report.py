"""Publish only the activation error summaries, deployment budgets and task counts."""

import dense_input_trial as t
import dense_joint_report as joint
from dense_channel_report import table
from followups import row
from width_study import read

u = t.u
a, b, f = u.PANELS
START = "**Can the full adapter inputs separate reasoning and tool use?**"


def number(x):
    return f"{x:.6g}"


def screens():
    methods = []
    sites = []
    grids = []
    for label, mod in zip(("Full", "Fourth", "Families"), u.PANELS, strict=True):
        if not mod.DONE.exists():
            continue
        data = mod.checked()
        entries = data["sites"]
        avg = a.averages(entries)
        if mod != a:
            avg[b.RAW] = [
                sum(s[b.RAW][j] for s in entries) / len(entries) for j in range(3)
            ]
        for name, results in avg.items():
            methods.append(
                row(
                    label,
                    name,
                    *(number(z) for z in results),
                    "yes"
                    if name == a.FIT and data["pass"]
                    else "no"
                    if name == a.FIT
                    else "—",
                )
            )
        for s in entries:
            v = s["errors"]
            sites.append(
                row(
                    label,
                    s["layer"],
                    *(number(z) for z in v[a.FIT]),
                    *(
                        number(z)
                        for k in (a.CENTER, a.SHUFFLE, a.SOFT)
                        for z in v[k][:2]
                    ),
                    "yes" if a.passes(v) else "no",
                )
            )
            if mod != a:
                values = s["grid"][a.FIT]
                k = b.choose(values)
                grids.append(
                    row(
                        label,
                        s["layer"],
                        k,
                        *(
                            number(z)
                            for pair in (values[-1], values[k], s[b.RAW][:2])
                            for z in pair
                        ),
                    )
                )
    if not methods:
        return []
    return [
        START
        + " [Input fit](ACTIVATIONS.md#can-the-inputs-to-four-adapter-directions-separate-work-from-tool-use) and [calibration](ACTIVATIONS.md#can-separate-calibration-prevent-a-one-sided-fit). The 512 development histories contain three work stages for 128 prompts and 128 tool histories. Full fits all of them. Fourth and Families fit 384 and use 128 to calibrate the strength of the change. Fourth takes every fourth prompt. Families holds out complete families and topics. All checks reuse the same separate 192 work and 64 tool histories at the wider width.",
        "",
        "Input is the proposed fit. Center is a midpoint preserving Joint on the mean start input. Shuffle changes training labels and soft is the earlier output-space sort. Raw omits strength calibration on the smaller fitting set. Work and tool numbers are squared errors relative to the original difference at each site, averaged over sites. Lower is better. Start is absolute mean squared displacement in the output basis before the common adapter multiplier. The pass test checks both tasks against center and shuffle and their sum against soft.",
        "",
        *table("Fit/Method/Work/Tools/Start/Pass", methods, 2),
        "The same comparison at each site. The per-site screen was applied after the full changes failed. The three checks at one layer share examples.",
        "",
        *table(
            "Fit/Layer/Work/Tools/Start/Center work/Center tools/Shuffle work/Shuffle tools/Soft work/Soft tools/Pass",
            sites,
            1,
        ),
        *(
            [
                "Strength is in thirty-seconds of the fitted change from a search anchor that preserves the shared start. The first two pairs of errors use calibration histories. Raw check uses the independent rows of the archive before any strength calibration.",
                "",
                *table(
                    "Fit/Layer/Strength/Raw cal work/Raw cal tools/Cal work/Cal tools/Raw check work/Raw check tools",
                    grids,
                    1,
                ),
            ]
            if grids
            else []
        ),
    ]


def passed(ref, original, edits, stable):
    if set(edits) != set(a.EDITS) or not stable:
        return False
    x = edits[a.FIT]
    return joint.passed(ref, original, x, stable) and all(
        len(x["unaided"] & ref["unaided"]) > len(edits[k]["unaided"] & ref["unaided"])
        for k in (a.SHUFFLE, a.CENTER)
    )


def overlap(wide, edited_wide, narrow, edited_narrow, teacher):
    gain, loss = edited_narrow - narrow, narrow - edited_narrow
    return [
        len(gain & (edited_wide - wide)),
        len(loss & (wide - edited_wide)),
        len(gain & wide),
        len(loss & wide),
        len(wide & narrow & teacher),
        len(edited_wide & edited_narrow & teacher),
    ]


def transfer(data, gold):
    rows = []
    for method in a.EDITS:
        records = [
            data.get((width, version), {})
            for width in (a.WIDE, a.NARROW)
            for version in (t.j.JOINT, method)
        ]
        for skill, teacher in gold.items():
            if all(skill in rec for rec in records):
                values = overlap(*(rec[skill] for rec in records), teacher)
                rows.append(row(method, skill, *values))
    if not rows:
        return []
    return [
        "Match individual successes across widths. Shared gains and losses count the same change at both widths relative to Joint. Recovered and broken count changes at 2.98B on cases the unedited 3.25B file solved. Before and after count teacher successes retained simultaneously at both widths.",
        "",
        *table(
            "Edit/Skill/Shared gains/Shared losses/Recovered/Broken/Before/After",
            rows,
            2,
        ),
    ]


def task_rows():
    stage = t.stage()
    if not any(stage.tool_marker(w, a.FIT).is_file() for w in u.WIDTHS):
        return []
    import dense_report

    gold = dict(dense_report.teacher()[1])
    study = t.d.draw().suite()
    inputs = study.dataset()
    qs = inputs[0][0]
    draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
    gold.update(joint.old.prior.earlier.split(study.teacher(inputs), draws))
    outcomes = []
    timers = []
    verdict = []
    data = {}
    for w in u.WIDTHS:
        stable = True
        complete = {}
        for method in (t.j.JOINT, *t.ORDER):
            model = t.base if method == t.j.JOINT else stage
            file = model.tool_marker(w, method)
            if not file.exists():
                continue
            scores = dict(model.tool_checked(w, method))
            doc = read(file)["data"]
            seconds = sum(doc[k]["seconds"] for k in ("first", "second"))
            timers.append(
                row(
                    w,
                    method,
                    "tools",
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{seconds:.2f}",
                    "—",
                    "—",
                )
            )
            if method != u.RESTORE and model.marker(w, method).exists():
                _, runs, docs = model.runner().checked(w, method, inputs)
                hits, ok, _ = joint.old.audit.result(runs, docs, draws)
                stable &= ok
                scores.update(hits)
                if method in a.EDITS:
                    complete[method] = scores
                for mode, rec in docs.items():
                    timers.append(
                        row(
                            w,
                            method,
                            mode,
                            *joint.old.prior.parallel.cost(rec),
                            "yes" if ok else "no",
                        )
                    )
            data[w, method] = scores
            for skill, observed in scores.items():
                outcomes.append(
                    row(
                        w,
                        method,
                        skill,
                        *joint.differences(
                            observed,
                            gold[skill],
                            data[w, t.j.JOINT][skill],
                            data[a.WIDE, method][skill],
                        ),
                    )
                )
        if len(complete) == 3:
            stage.tool_checked(w, u.RESTORE)
            ok = passed(gold, data[w, t.j.JOINT], complete, stable)
            verdict.append(w + " " + ("passed." if ok else "failed."))
    return [
        "Counts below use the unmodified Joint at each width and the same edit at the wider width as references. Reading, search, unaided pairs, supplied evidence and games are scored separately.",
        "",
        *table(
            "Width/Edit/Skill/Solved/Teacher kept/Missed/Extra/Joint gain/Joint lost/Wide gain/Wide lost",
            outcomes,
            3,
        ),
        *table("Width/Edit/Run/MiB/Seconds/Tokens/Repeat", timers, 3),
        *transfer(data, gold),
        " ".join(verdict) or "Full comparison pending.",
        "",
    ]


def report():
    rows = screens()
    if not u.DONE.exists():
        return rows
    files = u.checked()
    versions = []
    for w in u.WIDTHS:
        for v in (*u.EDITS, u.RESTORE):
            doc = files[u.key(w, v)]
            versions.append(
                row(
                    w,
                    v,
                    doc["parameters"],
                    doc["bytes"],
                    0 if v == u.RESTORE else 4 * 8448,
                )
            )
    return [
        *rows,
        "[Single-site follow-up](ACTIVATIONS.md#does-the-repeatable-layer-2-fit-help-complete-decisions). Apply the full fit at the intersection of qualifying sites. Only layer 2 passed in every comparison. The four input rows transfer unchanged. The final site remains rank 32. Restore is the original Joint deployment. The entries column counts storage locations eligible for change. Rounding can leave some entries unchanged.",
        "",
        *table("Width/Edit/Parameters/Bytes/Entries", versions, 2),
        *task_rows(),
    ]
