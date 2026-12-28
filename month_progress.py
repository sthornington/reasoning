"""Do predictions about temporary scale changes survive a packed export?"""

import month_pack as p
from followups import row
from width_study import read


def table(n, guide):
    doc = read(p.marker(n, guide))
    cfg = p.config(n, guide)
    entries = p.verify(doc, cfg)
    base = cfg["base"]
    arms = (base, *p.keys(n, guide))
    changed = []
    for k in arms:
        changed.append(
            row(
                p.t.FILES[k],
                f"{cfg['parameters']:,}",
                f"{cfg['bytes']:,}",
                f"{entries[k]['updated']:,}" if k in entries else 0,
            )
        )
    return changed, *comparisons(base, arms)


def comparisons(base, arms):
    import gate_trial as g
    import writer_unaided as ua

    tasks, costs = [], []

    def add(name, k, current, prior, reference, mem, seconds):
        for label, wins in current.items():
            tasks.append(
                row(
                    name,
                    p.t.FILES[k],
                    label,
                    *ua.compare(reference[label], prior[label], wins),
                    len(prior[label] - wins),
                )
            )
        costs.append(row(name, p.t.FILES[k], f"{mem:,.1f}", f"{seconds:.1f}"))

    def sets(score):
        return {
            "Correct month, no observation": {
                v for v in score["first"] if v[1] == "card"
            },
            "Correct month, misleading": {
                v for v in score["first"] if v[1] == "mismatch"
            },
            "Complete searches": score["minimal"],
            "Reading": score["reading"],
        }

    for mode, limit in g.t.MODE.items():
        ready = [k for k in arms if g.marker(k, mode).exists()]
        if len(ready) < 2 or base not in ready:
            continue
        prior = sets(g.checked(base, mode)[0])
        ref = sets(g.checked("teacher", mode)[0])
        for k in ready:
            item, cost = g.checked(k, mode)
            add(
                f"Tools {limit}",
                k,
                sets(item),
                prior,
                ref,
                sum(cost["buffers"].values()),
                cost["seconds"],
            )
    for panel, bench in ua.PANELS.items():
        ready = [k for k in arms if bench.marker(k).exists()]
        if len(ready) < 2 or base not in ready:
            continue
        ref = ua.unpack(ua.checked("teacher", panel))
        parts = {
            k: ua.summary(read(bench.marker(k)), bench.spec(k), panel) for k in ready
        }
        for k, item in parts.items():
            add(
                panel.capitalize(),
                k,
                ua.unpack(item),
                ua.unpack(parts[base]),
                ref,
                item["buffers"],
                item["seconds"],
            )
    return tasks, costs


def report():
    files, results, budget = [], [], []
    for n in p.t.WIDTHS:
        for guide in p.GUIDES:
            if p.marker(n, guide).exists():
                a, b, c = table(n, guide)
                files += a
                results += b
                budget += c
    if not files:
        return []
    lines = [
        "### Does the quiet projection improve complete requests?",
        "",
        "Each [packed intervention](ACTIVATIONS.md#does-the-quiet-projection-improve-complete-requests) changes scale values in one quantized feedforward output. The corresponding matched-actions file supplies the baseline. The number of stored parameters, directory, all other tensors and quantization codes are unchanged. These files use no adapter.",
        "",
        "| Model | Parameters | Bytes | Scales changed |",
        "|---|---:|---:|---:|",
        *files,
        "",
    ]
    if results:
        lines += [
            "The model has to generate its own commands. Correct month counts first requests for the right month among 24 trials. Complete searches include every condition requiring a lookup on the independent catalog. Reference is the 120B score with the same budget. Gained and lost compare retained reference successes with the matched file. All lost counts every baseline success lost, including cases the reference missed.",
            "",
            "| Panel | Model | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *results,
            "",
            "Runtime buffers and total batched inference seconds on the GB10.",
            "",
            "| Panel | Model | MiB | Seconds |",
            "|---|---|---:|---:|",
            *budget,
            "",
        ]
    return lines
