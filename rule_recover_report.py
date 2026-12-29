"""Report causal repairs, training cost and teacher overlap after deployment."""

from statistics import mean

import rule_recover_trial as trial
from followups import row
from width_study import read

m, fit = trial.m, trial.fit


def numbers(indices):
    return ", ".join(str(i) for i in indices)


def mapping():
    rows, sites, single = [], [], []
    for k in m.BASES:
        if not m.marker(k).exists():
            continue
        data, scores = m.checked(k)
        keep = m.config(k)["keep"]
        for i in range(m.first_gap(keep), len(keep)):
            single.append(
                row(
                    k,
                    keep[i],
                    *(f"{x:.4f}" for vals, d in scores for x in (*d[i], vals[i])),
                )
            )
        for split, raw, (values, changes) in zip(
            ("Select", "Check"), data["splits"], scores, strict=True
        ):
            for method, ids in data["sites"].items():
                sites.append(
                    row(
                        k,
                        split,
                        method,
                        numbers(keep[i] for i in ids),
                        f"{mean(changes[i][0] for i in ids):.4f}",
                        f"{mean(changes[i][1] for i in ids):.4f}",
                        f"{mean(values[i] for i in ids):.4f}",
                    )
                )
            for skill, r in raw.items():
                rows.append(
                    row(
                        k,
                        split,
                        skill,
                        r["positions"],
                        r["agree"],
                        f"{r['loss_error']:.4f}",
                        f"{r['parent']:.4f}",
                        f"{r['loss']:.4f}",
                        *(
                            f"{mean(r['loss'] - r['effects'][i][0] for i in data['sites'][method]):.4f}"
                            for method in m.METHODS
                        ),
                    )
                )
    if not rows:
        return []
    return [
        "### Can intact activations rescue a reduced model’s next decision?",
        "",
        "The [intervention](ACTIVATIONS.md#can-repairing-the-surviving-blocks-recover-whole-decisions) supplies a single retained feed-forward output at response prediction positions. It measures the change in correct token loss, in nats. Each site is tested on its own. Positive values mean the matching intact activation helped. Baseline compares with the unedited reduced file. Other compares with a different example of the same skill at the same perturbation size before rounding. Selection uses the smaller of the two gains within each skill, averaged equally across skills. The second panel reuses the locked sites.",
        "",
        "| File | Split | Placement | Original blocks | Baseline | Other | Selection score |",
        "|---|---|---|---|---:|---:|---:|",
        *sites,
        "",
        "The first seven blocks have identical activations in both models. The table lists every remaining survivor by its original number. The score averages the smaller gain within each skill. It can be negative even if both overall gains are positive.",
        "",
        "| File | Block | Select baseline | Select other | Select score | Check baseline | Check other | Check score |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *single,
        "",
        "The BF16 reconstruction reads the deployed tensors. Native agreement counts equal leading tokens with the actual reduced GGUF on the same verified prefixes. Error is the mean absolute difference in target loss from native inference. Parent and Reduced are unedited losses in BF16. The three gains average the individual baseline comparisons for the sites in each placement.",
        "",
        "| File | Split | Skill | Tokens | Native agreement | Error | Parent | Reduced | Mapped | Random | Spread |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def panels(k, panel, files):
    from rule_joint_report import categories

    t, y = trial.t, trial.year
    if panel == "year":
        group = y.other.categories
        teacher = group(y.other.season.checked("teacher")[0]["teacher"])
        intact = group(y.checked("repeat", read(t.isolate.DONE)["files"]))
        base = group(y.checked(k, files))
        return group, teacher, intact, base, ("Both Search", "Both Read")

    def group(x):
        return categories(panel, x)

    teacher = group(t.b.teacher(panel))
    intact = group(t.original(panel)[0])
    base = group(t.checked(k, panel, files)[0])
    return (
        group,
        teacher,
        intact,
        base,
        ("All searches", "All readings") if panel == "direct" else tuple(teacher),
    )


def deployment():
    rows, training, costs = [], [], []
    for k in m.BASES:
        if not fit.marker(k).exists():
            continue
        files = read(m.large.DONE)["files"]
        parent = files[k]
        adapters = fit.checked(k)
        for method, rec in adapters.items():
            size = rec["bytes"] + parent["bytes"]
            losses = rec["losses"]
            training.append(
                row(
                    k,
                    method,
                    f"{rec['parameters']:,}",
                    f"{rec['bytes']:,}",
                    f"{parent['parameters'] + rec['parameters']:,}",
                    f"{size:,}",
                    f"{100 * (1 - size / m.large.f.fit.PARENT_BYTES):.2f}%",
                    *(
                        f"{mean(s[j] for s in block):.3f}"
                        for block in (losses[:5], losses[-5:])
                        for j in (0, 1)
                    ),
                )
            )
        for panel in trial.PANELS:
            if (
                panel in trial.live.PANELS
                and trial.marker(k, trial.RESET, panel).exists()
            ):
                trial.checked(k, trial.RESET, panel)
            methods = [a for a in m.METHODS if trial.marker(k, a, panel).exists()]
            if not methods:
                continue
            group, teacher, intact, base, labels = panels(k, panel, files)
            for method in methods:
                result, (seconds, buffers) = trial.checked(k, method, panel)
                deployed = group(result)
                costs.append(
                    row(
                        k,
                        method,
                        panel,
                        f"{seconds:.2f}",
                        f"{buffers['adapter']:.2f}",
                        f"{sum(buffers.values()):,.2f}",
                    )
                )
                for label in labels:
                    n, b, z, g, l, goal, hit, miss, won, lost = trial.t.b.compare(
                        teacher[label], base[label], deployed[label]
                    )
                    rows.append(
                        row(
                            k,
                            panel,
                            method,
                            label,
                            n,
                            len(intact[label][1]),
                            b,
                            z,
                            g,
                            l,
                            goal,
                            hit,
                            miss,
                            won,
                            lost,
                        )
                    )
    if not training:
        return []
    lines = [
        "### What can the smaller files recover from teacher demonstrations?",
        "",
        "Each placement gets the same 44 updates and 737,280 trainable parameters. Mapped and Random allocate rank 16 to four projections. Spread uses rank four at sixteen projections. The GGUF adapter stays separate. Totals count both files, including padding. Losses average the first and last five training steps. The work and answer parts of each reasoning example get equal weight. Lower training loss alone cannot establish retention.",
        "",
        "| File | Placement | Added parameters | Added bytes | Total parameters | Total bytes | Saved | Tool start | Reason start | Tool end | Reason end |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *training,
        "",
    ]
    if rows:
        lines.extend(
            [
                "The models act independently without interventions. Direct uses the two offline catalogs, Year requires success under both phrasings on alternate records, and Fresh is the reused paired reasoning and game panel. Gained and Lost refer to the unedited smaller file. Kept and Missed divide the 120B teacher’s successes. The final columns restrict changes to those successes.",
                "",
                "| File | Panel | Placement | Skill | Cases | Intact | Reduced | Edited | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
                "Seconds sum inference calls across each workload, excluding loading. Buffers include model, adapter, compute and KV allocations on the server.",
                "",
                "| File | Placement | Panel | Seconds | Adapter MiB | Buffers MiB |",
                "|---|---|---|---:|---:|---:|",
                *costs,
                "",
            ]
        )
    return lines


def report():
    return mapping() + deployment()
