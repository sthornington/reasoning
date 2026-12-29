"""Separate local residual fit, deployed token agreement and completed decisions."""

import rule_card_fresh as fresh
from followups import row
from width_study import read

live = fresh.live
replay = live.restore
fit = replay.fit
t = live.t


def diagnostics(k):
    cfg = replay.trace.checked(k)
    files = fit.checked(k + "-phase")
    scored = replay.checked(k)
    base = live.w.trace.inventory(k)[k]
    for mode in ("base", *fit.MODES):
        edit = files.get(k + "-" + mode)
        key = k if not edit else k + "-" + mode
        values = edit["residual"] if edit else dict.fromkeys(fit.PHASES, 1)
        hits, cost, first, second = scored[mode]
        yield row(
            key,
            cfg["missing"],
            *(f"{values[p]:.3f}" for p in fit.PHASES),
            hits,
            *(f"{v:.3f}" for v in (cost, first, second)),
            f"{base['parameters'] + (edit['parameters'] if edit else 0):,}",
            f"{base['bytes'] + (edit['bytes'] if edit else 0):,}",
        )


def panel(task, scores):
    import rule_joint_report as r

    if task == "year":
        values = live.year.other.categories(scores)
        keys = ("Both Search", "Both Read")
    else:
        values = r.categories(task, scores)
        keys = ("All searches", "All readings") if task == "direct" else tuple(values)
    return {k: values[k] for k in keys}


def measure(k, mode, task):
    name = k + "-" + mode
    if mode == "base":
        files = live.w.trace.inventory(k)
        if task != "year":
            scores, (seconds, buffers) = t.checked(k, task, files)
            return scores, seconds, sum(buffers.values())
        scores = live.year.checked(k, files)
        data = read(live.year.marker(k))["data"]
    elif task == "fresh":
        scores = fresh.checked(name)
        return scores, scores["seconds"], scores["buffers"]
    else:
        scores, data = live.checked(name, task)
    seconds = sum(data[p]["seconds"] for p in ("first", "second"))
    return scores, seconds, sum(data["buffers"].values())


def outcomes(ready):
    import rule_joint_report as joint
    import rule_span_report as span

    behavior, costs = [], []
    openings, stages = [], []
    for task in (*live.PANELS, "fresh"):
        target = None
        for k in ready:

            def available(m, owner=k, test=task):
                name = owner + "-" + m
                file = (
                    fresh.marker(name) if test == "fresh" else live.marker(name, test)
                )
                return file.exists()

            modes = [m for m in fit.MODES if available(m)]
            if not modes:
                continue
            if target is None:
                teacher = (
                    live.season.checked("teacher")[0]["teacher"]
                    if task == "year"
                    else t.b.teacher(task)
                )
                target = panel(task, teacher)
            if task != "fresh" and available("back"):
                modes.append("back")
            for m in ("base", *modes):
                key = k if m == "base" else k + "-" + m
                scores, seconds, buffers = measure(k, m, task)
                values = panel(task, scores)
                if task == "direct":
                    path = t.marker(k, task) if m == "base" else live.marker(key, task)
                    records = read(path)["data"]
                    openings.append(joint.opening(key, records))
                    stages.append(row(key, *span.errors(records, scores)))
                costs.append(row(task, key, f"{seconds:.2f}", f"{buffers:,.2f}"))
                if m == "base":
                    base = values
                for label, result in values.items():
                    behavior.append(
                        row(
                            task,
                            key,
                            label,
                            *t.b.compare(target[label], base[label], result),
                        )
                    )
    if not behavior:
        return []
    return [
        "### Did replacing the missing update restore complete decisions?",
        "",
        "Each reference is the same reduced model without an adapter. Back repeats it after all three tests and requires exact action records. Direct combines the two panels of the first catalog. Year requires both wordings of a case. Fresh covers unaided reasoning pairs and games. A pair needs both answers correct. The final four columns count only successes of the 120B teacher. Gains and losses compare the same problems before and after each intervention. Only completed trials appear.",
        "",
        "| Task | File | Capability | Cases | Base | Solved | Gains | Losses | Teacher | Kept | Missed | Shared gains | Shared losses |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *behavior,
        "",
        "On the first catalog, the 240 opening responses include requests on supplied readings. The next table follows only the searches that started with the required tool and argument. Next counts missing or incorrect second requests. Extra counts unnecessary requests after the correct sequence. Invalid end counts malformed or unfinished final answers. The final column counts tool use on the 48 supplied readings.",
        "",
        "| File | At limit | Invalid | Database | Web | Direct answer |",
        "|---|---:|---:|---:|---:|---:|",
        *openings,
        "",
        "| File | Correct start | Next | Extra | Invalid end | Bad citation | Wrong verdict | Complete | Reading calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stages,
        "",
        "Seconds cover the run’s engine calls. Buffer totals include model, cache, compute and any adapter on the GB10. These exclude process overhead and do not estimate peak resident memory. Early failures can shorten a run.",
        "",
        "| Task | File | Seconds | Buffers MiB |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]


def report():
    ready = [k for k in replay.trace.BASES if replay.marker(k).exists()]
    if not ready:
        return []
    return [
        "### How much of one missing update can a small adapter reproduce?",
        "",
        "The [rank 16 projection](ACTIVATIONS.md#can-a-small-down-projection-replace-one-missing-block) predicts a single missing block’s contribution. Low2 supplies targets to Plus13 and Plus17. Omit6 supplies targets to Open2 and Span2. Each donor and recipient produced identical features and residuals at the preceding block on all 2,044 sampled positions. Each adapter adds 184,320 parameters and 368,960 bytes. Totals include the adapter. The donor is absent at deployment.",
        "",
        "Phase balances tasks, prompts and stages. Uniform weights each token equally. Shift reassigns targets to different prompts within task and stage. Context, opening and later report held-out residual error as a fraction of the unedited error. Lower is better. Agreement counts top predictions matching the local donor across 44 prompts excluded from fitting. Divergence averages 1 − exp(−KL) equally by task and split. The two halves each contain 22 prompts used in previous diagnostics. Removing every adapter restored the original logits exactly. None of these measures scores the 120B teacher’s behavior.",
        "",
        "| File | Missing block | Context | Opening | Later | Agreement | Divergence | First half | Second half | Parameters | Bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(line for k in ready for line in diagnostics(k)),
        "",
        *outcomes(ready),
    ]
