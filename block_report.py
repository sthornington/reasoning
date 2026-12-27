"""Aggregate physical compression results without exporting weight coordinates or answers."""

from statistics import mean

import block_cpu as cpu
import block_pair as paired
import block_response as causal
from followups import row
from width_study import read

t = cpu.t
b = t.b


def cpu_runs():
    if not t.BENCH.exists():
        return []
    timings = t.bench.checked(read(t.BENCH), t.setup())
    rows = []
    for k, title in t.FILES.items():
        sizes = b.checked(k) if k in b.KEYS else b.o.checked(k)
        pair = [q for q in timings if q["file"] == k]
        rows.append(
            row(
                title,
                f"{sizes['parameters']:,}",
                f"{sizes['bytes']:,}",
                *(f"{s['peak']:,.1f}" for s in pair),
                *(f"{s['seconds']:.2f}" for s in pair),
            )
        )
    return [
        "### Do the narrower files run on CPU?",
        "",
        "Each run uses three GB10 CPU threads and one request slot. After a warmup, generate exactly sixteen tokens on the same uncached prompt. Reverse file order on the second pass. Peak resident memory includes the server. The 120B teacher was active on the shared system, so timing differences need a separate repeat on the target machine.",
        "",
        "| File | Parameters | Bytes | First MiB | Second MiB | First seconds | Second seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def small():
    table = []
    for k, title in t.FILES.items():
        batch = t.r.marker(k, "direct")
        versions = {}
        if batch.is_file():
            t.r.checked(k, "direct")
            original = read(batch)["rows"]
            versions["Batched GPU"] = [
                (original[i]["done"], original[i]["answer"]) for i in cpu.INDICES
            ]
        for gpu, label in ((False, "Single CPU"), (True, "Single GPU")):
            mark = cpu.marker(k, gpu)
            if mark.is_file():
                cpu.checked(k, gpu)
                versions[label] = [(q["done"], q["text"]) for q in read(mark)["rows"]]
        for label, answers in versions.items():
            right = [
                done and text == q.gold
                for (done, text), q in zip(answers, cpu.questions(), strict=True)
            ]
            agreements = [
                sum(x == y for x, y in zip(answers, versions[z], strict=True))
                if z in versions and z != label
                else "–"
                for z in ("Batched GPU", "Single CPU")
            ]
            table.append(
                row(
                    title,
                    label,
                    sum(right),
                    sum(all(right[j : j + 6]) for j in range(0, len(right), 6)),
                    sum(not d for d, _ in answers),
                    *agreements,
                )
            )
    if not table:
        return []
    return [
        "### Do single requests give the same answers?",
        "",
        "Use the first starting point from every fourth new map. All four starts require six answers. The three runtimes share the file and a 24-token deadline. The last columns count identical completion status and answer text among 24 attempts. Device, batch, cache history and execution order can all change the result. Four maps are only a deployment check.",
        "",
        "| File | Runtime | Answers /24 | Starts /4 | Cut | Same as batched GPU | Same as single CPU |",
        "|---|---|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]


def orders():
    if not paired.DONE.is_file():
        return []
    groups = paired.checked()
    layers = set(b.o.checked(b.SOURCE)["sorted_layers"])
    all_layers = set(range(b.f.N))
    rows = []
    for label, ids in (
        ("All", all_layers),
        ("Originally sorted", layers),
        ("Originally unsorted", all_layers - layers),
    ):
        for k, title in b.KEYS.items():
            a, z = (
                [groups[arm][i][k]["check"] * 100 for i in sorted(ids)]
                for arm in paired.ORDERS
            )
            delta = [y - x for x, y in zip(a, z, strict=True)]
            rows.append(
                row(
                    label,
                    title,
                    len(ids),
                    f"{mean(a):.3f}%",
                    f"{mean(z):.3f}%",
                    f"{mean(delta):+.3f}",
                    sum(q < 0 for q in delta),
                )
            )
    return [
        "### What does sorting change within the same layer?",
        "",
        "For each layer compare the original channel order and the order by activation energy. Both start from Q3_K compression of that same layer. Compute removal plans again under each ordering. The check uses the same 64 output coordinates for both. The last rows group the layers by their placement in the deployed parent.",
        "",
        "Change is sorted minus original in percentage points. Lower counts layers where the estimated loss from removing groups fell. Each value uses the output of its own uncut quantized layer as the reference. It excludes any damage from quantization itself and cannot predict behavior on its own.",
        "",
        "| Layers | Method | Count | Original | Sorted | Change | Lower |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def intervention():
    if not causal.DONE.exists():
        return []
    data = causal.checked()
    base = data["scores"][causal.PARENT]
    summary, detail = [], []
    for phase, label in (("select", "First"), ("replicate", "Second")):
        for k, title in t.FILES.items():
            if k == t.h.LEAD:
                res = base[phase]
                checks = ["–"] * 3
            else:
                info = data["scores"][k]
                res = info["physical"][phase]
                cmp = info["match"]
                checks = [
                    "Yes" if cmp["exact"] else "No",
                    f"{cmp['maximum']:.4f}",
                    cmp["different"],
                ]
            summary.append(
                row(
                    label,
                    title,
                    res["joint"],
                    f"{res['web']:.3f}",
                    res["exact"],
                    res["sets"],
                    f"{res['rule']:.3f}",
                    *checks,
                )
            )
        for i, rec in enumerate(data["single"]):
            a = rec[phase]
            detail.append(
                row(
                    label,
                    i,
                    a["joint"],
                    a["exact"],
                    *(f"{a[q] - base[phase][q]:+.4f}" for q in ("web", "rule")),
                )
            )
    return [
        "### What changes when the chosen blocks stop contributing?",
        "",
        "The first-token test uses two separate groups of six original exhibits and two new maps per group. Lookup requires requesting an absent observation and starting an answer when present. Rule counts correct first letters and complete six-letter sets. Scores are mean log probabilities. The lookup score conditions on action starts. The rule score uses the full vocabulary.",
        "",
        "Compare the intervention at all layers against weights decoded from the actual file. The last columns compare all first-token logits across both panels. They show exact agreement, maximum absolute difference, and top-token disagreements. Each rollback must reproduce the reference. These checks use BF16 arithmetic and are separate from the standalone tests.",
        "",
        "| Panel | File | Lookup /12 | Score | Rule /36 | Sets /6 | Score | Exact | Max gap | Different /120 |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
        *summary,
        "",
        "Each row below removes the joint selection from one layer alone. Score changes compare with the organized parent. Positive is better.",
        "",
        "| Panel | Layer | Lookup /12 | Rule /36 | Lookup change | Rule change |",
        "|---|---:|---:|---:|---:|---:|",
        *detail,
        "",
    ]


def report():
    if not b.DONE.exists():
        return []
    records = read(b.DONE)["records"]
    rows = []
    for k, title in b.KEYS.items():
        b.checked(k)
        avg = [mean(r[k][p] for r in records) * 100 for p in ["fit", "check"]]
        rows.append(
            row(
                title,
                *(f"{v:.3f}%" for v in avg),
                sum(r[k]["drop"] == r["cut-joint"]["drop"] for r in records),
                sum(r[k]["check"] < r["cut-isolated"]["check"] for r in records),
            )
        )
    return [
        "## Can we remove packed channels from the selected nineteen-layer ordering?",
        "",
        "Keep 24 of 33 groups of 256 channels in every feed-forward layer. Remove each group's gate and up rows and matching down columns. The padded group always goes. The widths fall from 8,352 active channels to 6,144. Reopen every file and compare all surviving quantized codes byte for byte. The reference and all three smaller files retain identical attention weights.",
        "",
        "The joint selection estimates the energy of the sum of removed contributions, including cancellation. Isolated adds their individual energies. The third version uses channel activation energy alone. They all use the same earlier second moments from 65,536 tokens. Fit and Check use disjoint samples of 64 output coordinates per layer on those same moments. Each percentage averages the estimated lost signal energy relative to that layer's full output. Lower is better. These percentages cannot measure behavioral loss.",
        "",
        "| Method | Fit | Check | Same removals as joint /26 | Lower check error than isolated /26 |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
        *orders(),
        *cpu_runs(),
        *small(),
        *intervention(),
    ]
