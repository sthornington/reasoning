"""Aggregate matched native cuts, activations and independent decisions."""

from statistics import mean

import dense_recover_trial as v
from followups import row
from width_study import read

p, h = v.p, v.h


def advanced(results):
    def counts(k):
        ids = results[k]["unaided"]
        n = sum(i.startswith("draw0-") for i in ids)
        return (n, len(ids) - n)

    return all(
        counts(p.FIT)[j] > counts(k)[j]
        for k in (p.RAW_FIT, p.CONDITIONAL)
        for j in (0, 1)
    )


def performance(k):
    a, b = p.paths(k)
    return (
        p.c.d.PARAMS + p.PARENT_ADAPTER
        if k in (p.BASE, p.RESET)
        else p.PARAMS + p.ADAPTER_PARAMS,
        a.stat().st_size + b.stat().st_size,
    )


def stage(rows):
    return [mean(x[j] for x in rows) for j in (0, 1)]


def cumulative(labels, results):
    out = []
    for k, cur in results.items():
        for name in labels:
            x = cur[name]
            b = results[p.BASE][name]
            gold = results[h.TEACHER][name]
            first = sum(
                (int(j) < 12 if name == "games" else j.startswith("draw0-")) for j in x
            )
            out.append(
                row(
                    k,
                    name,
                    first,
                    len(x) - first,
                    len(x),
                    len(x - b),
                    len(b - x),
                    len(gold - x),
                    len(x - gold),
                )
            )
    return out


def report(teachers):
    if not p.DONE.exists():
        return []
    data = p.files()
    layers = data["layers"]
    changed = sum(
        z["scores"][p.LOCAL]["drop"] != z["scores"][p.CONDITIONAL]["drop"]
        for z in layers
    )
    replay = stage([z["replay"] for z in layers])
    values = []
    local = {}
    native = {}
    for k in p.ARMS:
        local[k] = stage([z["scores"][k]["check"] for z in layers])
        if v.marker(k, v.TRACE).exists():
            native[k] = v.traced(k)["loss"]
        values.append(
            row(
                k,
                *(f"{a:.6f}" for a in local[k]),
                *([f"{a:.6f}" for a in native[k]] if k in native else ["—", "—"]),
            )
        )
    lines = [
        "### Can a smaller model repair the channels it gives up?",
        "",
        f"In this [physical reduction](ACTIVATIONS.md#which-channels-can-the-surviving-weights-replace) each layer loses 2,560 of 8,448 channels. Local minimizes the change to its output. Conditional discounts changes that 28 directions of surviving activations can reproduce. They select different groups in {changed} of 26 layers. The rows ending in fit activate those repairs. All four use the same adapter dimensions. Every surviving weight code was checked against the parent.",
        "",
        "The 512 fitting histories are separate from the 256 checks. Branch error uses the parent’s measured channel inputs and decoded down matrices with each layer held in isolation. Final error comes from running the entire exported model. Each value is a mean ratio of squared errors to squared parent signals. Changes measure the difference within matched histories. The native model has the search adapter active throughout.",
        "",
        f"Summing the independently decoded parent groups differed from the native branch output by {replay[0]:.6f} for levels and {replay[1]:.6f} for changes on this scale. The local predictions have this limitation. We measure the native result separately.",
        "",
        "| File | Branch levels | Branch changes | Final levels | Final changes |",
        "|---|" + "---:|" * 4,
        *values,
        "",
    ]
    if v.marker(p.RESET, v.TRACE).exists():
        v.traced(p.RESET)
        verdict = (
            "passed"
            if all(
                s[p.FIT][j] < s[p.RAW_FIT][j] for s in (local, native) for j in (0, 1)
            )
            else "failed"
        )
        lines.extend(
            [
                f"The prediction that Conditional would beat Local after repair on both measures at both stages {verdict}. Restoring the parent reproduced all 256 native traces exactly.",
                "",
            ]
        )
    if not v.marker(p.BASE, v.TOOLS).exists():
        return lines
    tools = teachers()[1]
    use = []
    memory = []
    for k in p.ORDER:
        src = v.marker(k, v.TOOLS)
        if not src.exists():
            break
        x = v.checked(k, v.TOOLS)
        if k == p.BASE:
            base = x
        doc = read(src)["data"]
        memory.append(
            row(
                k,
                *(f"{z:,}" for z in performance(k)),
                f"{sum(doc['buffers'].values()):,.2f}",
                f"{sum(doc[g]['seconds'] for g in ('first', 'second')):.2f}",
            )
        )
        use.append(
            row(
                k,
                *(
                    n
                    for j in ("search", "reading")
                    for n in (
                        len(x[j]),
                        len(x[j] - base[j]),
                        len(base[j] - x[j]),
                        len(tools[j] - x[j]),
                    )
                ),
            )
        )
    lines.extend(
        [
            "File costs include the adapter, including zero entries. The tool runtime reports allocated buffers, which do not measure peak system memory. Time sums generation calls over both local catalogs, with one timing per deployment.",
            "",
            "| File | Parameters | Bytes | Tool buffers MiB | Seconds |",
            "|---|" + "---:|" * 4,
            *memory,
            "",
            f"With up to 768 tokens per action, the 120B teacher completed {len(tools['search'])} searches and {len(tools['reading'])} readings. Students have 24 tokens per action. Gained and lost count differences from the active parent. Missed counts teacher successes lost.",
            "",
            "| File | Search /192 | Gained | Lost | Missed | Reading /48 | Gained | Lost | Missed |",
            "|---|" + "---:|" * 8,
            *use,
            "",
        ]
    )
    if len(use) == len(p.ORDER):
        lines.extend(
            [
                "The restored parent reproduced every recorded search and reading action.",
                "",
            ]
        )
    if not v.marker(p.BASE, v.THINK).exists():
        return lines
    inputs = h.dataset()
    timings = []
    results = {h.TEACHER: h.checked(h.TEACHER, inputs)}
    for k in p.ORDER:
        file = v.marker(k, v.THINK)
        if not file.exists():
            break
        results[k] = v.checked(k, v.THINK, inputs=inputs)
        doc = read(file)
        timings.append(
            row(
                k,
                f"{sum(doc['buffers'].values()):,.2f}",
                f"{sum(a for a, _ in doc['calls']):.1f}",
                sum(n for _, g in doc["calls"] for n, _ in g),
            )
        )
    lines.extend(
        [
            "### What survived in independent reasoning and play?",
            "",
            "These two earlier draws include 96 unaided pairs, 16 supplied evidence pairs and 24 interactive games in total. Each pair needs both answers right. Games use strict scoring. Each model has 768 tokens per reply. Students reserve a final answer window. The files are identical to the search deployments. Gained and lost compare with the active parent. Missed and extra compare with the teacher.",
            "",
            "| File | Skill | A | B | Both | Gained | Lost | Missed | Extra |",
            "|---|---|" + "---:|" * 7,
            *cumulative(("unaided", *h.UNAIDED, "evidence", "games"), results),
            "",
            "| File | Buffers MiB | Generation seconds | Tokens |",
            "|---|---:|---:|---:|",
            *timings,
            "",
        ]
    )
    if p.RESET in results:
        verdict = "passed" if advanced(results) else "failed"
        lines.extend(
            [
                f"The repaired Conditional selection {verdict} the two-draw screen. The restored parent reproduced the question scores, lengths and game actions.",
                "",
            ]
        )
    return lines


def intervention():
    import dense_recover_early as e

    if not v.marker(p.RESET, v.TRACE).exists():
        return []
    rows = []
    vals = {}
    for k in p.ARMS:
        doc = v.traced(k)
        file = v.marker(k, v.TRACE).with_suffix(".bin")
        ref = e.metrics(file, file, 0) + doc["loss"]
        vals[k] = {0: ref}
        rows.append(row(k, "None", *(f"{x:.5f}" for x in ref)))
        if k in e.LAYOUTS:
            for m in e.MASKS:
                if not e.marker(k, m).is_file():
                    break
                z = e.measured(k, m)["errors"]
                vals[k][m] = z
                removed = (
                    ", ".join(str(i) for i in range(4) if m & (1 << i))
                    if m
                    else "Reopen"
                )
                rows.append(row(k, removed, *(f"{x:.5f}" for x in z)))
    lines = [
        "### Where did the repaired residual start to diverge?",
        "",
        "This [follow-up](ACTIVATIONS.md#which-early-repair-changed-the-next-attention-output) uses the same 256 check histories. Each model sees each history separately. The first three values divide squared error by parent energy over all 256 histories. The last two use the separate averages over history types and paired changes from the preceding comparison. Block numbering starts at zero. Branch 3 input is after its attention step. The parent is the original model with search active.",
        "",
        "| File | Repairs disabled | After block 2 | Branch 3 input | After block 3 | Final levels | Final changes |",
        "|---|---|" + "---:|" * 5,
        *rows,
        "",
    ]
    if not e.LOCK.exists():
        return lines
    choices = e.freeze()
    index = choices[p.RAW_FIT]
    selected = index.bit_length() - 1
    ok = choices[p.FIT] == index and all(
        vals[k][index][j] < vals[k][0][j] for k in e.LAYOUTS for j in (1, 3)
    )
    status = "passed" if ok else "failed"
    lines.extend(
        [
            f"The single repair selected on Local was block {selected}. The prediction of a repeated reduction in branch 3 input error and final residual error {status}. The two checks share examples. Both reopened files reproduced their complete traces.",
            "",
        ]
    )
    data = []
    for k in e.LAYOUTS:
        original = v.checked(k, v.TOOLS)
        for arm in e.TOOLS:
            if not e.tool_marker(k, arm).exists():
                break
            s = e.checked(k + "/" + arm)
            data.append(
                row(
                    k,
                    arm,
                    *(
                        x
                        for name in ("search", "reading")
                        for x in (
                            len(s[name]),
                            len(s[name] - original[name]),
                            len(original[name] - s[name]),
                        )
                    ),
                )
            )
    if data:
        lines.extend(
            [
                "Gains and losses here compare to the corresponding fully repaired file. Early disables all three early repairs. Downstream disables only block 3.",
                "",
                "| File | Removal | Search /192 | Gained | Lost | Read /48 | Gained | Lost |",
                "|---|---|" + "---:|" * 6,
                *data,
                "",
            ]
        )
    return lines
