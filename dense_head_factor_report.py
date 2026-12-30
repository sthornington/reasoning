"""Compare marginal effects of compact weights to isolated changes and whole files."""

import dense_head_factor as m
from followups import row

t = m.t
TITLE = "### Can we choose compact attention weights from their effect on the final prediction?"
HISTORIES = "History mean"


def pooled(scores):
    return m.average([scores[k] for k in t.earlier.STAGES])


def changes(plan, scores):
    for name, base, i, _ in m.switches(plan["benefit"]):
        estimate = plan["benefit"][i]
        before = m.objective(pooled(scores[base]), plan["scale"])
        after = m.objective(pooled(scores[name]), plan["scale"])
        effect = (before - after) * (1 if base == m.LOCAL else -1)
        yield (i, base, estimate, effect, estimate * effect > 0)


def tests(scores):
    def pair(file, view):
        return pooled(scores[file]) if view == HISTORIES else scores[file][view][:2]

    for view in (HISTORIES, *t.d.PARTS):
        candidate = pair(m.PICK, view)
        for key in (*m.PARENTS, m.REVERSE, m.ROTATE):
            other = pair(key, view)
            yield view, key, *(a < b for a, b in zip(candidate, other, strict=True))


def results(plan, scores):
    actual = list(changes(plan, scores))
    tests_done = list(tests(scores))
    passed = all(x and y for part, _, x, y in tests_done if part != t.d.PARTS[-1])
    lines = [
        f"Changing one block in isolation agreed with the predicted direction on {sum(int(c[-1]) for c in actual)} of eight interventions. Positive values favor the fitted random choice. Both columns use the same scales fixed during fitting. A tie fails the directional test.",
        "",
        "| Block | Other blocks | Predicted benefit | Observed benefit | Matched |",
        "|---:|---|---:|---:|---|",
        *(
            row(i, base, f"{pred:+.6f}", f"{obs:+.6f}", "yes" if match else "no")
            for i, base, pred, obs, match in actual
        ),
        "",
        f"The assembled file {'passed' if passed else 'failed'} the full comparison with the two parents and both controls. Each test requires a strict decrease. Negation is reported separately. These reused diagnostics compare the next token to the wider student. Autonomous reasoning, tool use and teacher retention need independent tests.",
        "",
        "| Panel | Compared with | Lower distance | Lower change error |",
        "|---|---|---|---|",
        *(
            row(view, key, "yes" if a else "no", "yes" if b else "no")
            for view, key, a, b in tests_done
        ),
        "",
        "| File | Stage | Squared Hellinger | Relative change error | Top choices changed |",
        "|---|---|---:|---:|---:|",
    ]
    for file in (*m.PARENTS, *m.NEW):
        for stage in m.metric_keys():
            a, b, n = scores[file][stage]
            lines.append(row(file, stage, f"{a:.6f}", f"{b:.6f}", n))
    return lines + [""]


def report():
    lines = [
        TITLE,
        "",
        "Two equally small files differ only in which queries survived and the corresponding fitted output weights. Merge uses the best local fit. Random fits the output weights after randomly choosing survivors. In [64 combinations](ACTIVATIONS.md#can-the-final-predictions-guide-the-organization-of-attention-heads) each of 26 blocks takes each version 32 times. All other weights stay fixed. We measure the final output on 256 fitting histories without using answer labels.",
        "",
        "For each file we average the squared Hellinger distance to the wider student over four stages. We do the same for relative squared error in the change between matched histories. Divide each mean by its value in Merge and average the ratios. Compare the scores with and without each block switched. Three-way interactions can bias that estimate. Test the four strongest estimates by changing a single block on separate histories in two backgrounds.",
        "",
    ]
    if not m.PLAN.exists():
        return lines + ["The choices are pending.", ""]
    plan = m.plan()
    fit = m.records(False)
    left, right = plan["halves"]
    benefits = plan["benefit"]
    choice = m.arrangements(benefits)[m.PICK]
    lines.extend(
        [
            f"The two halves of the fitting data agreed on the direction in {sum(a * b > 0 for a, b in zip(left, right, strict=True))} of 26 blocks. The assembled file uses the fitted random choice in {choice.count(1)} blocks. Inverse exchanges all choices. Rotate moves them by 13 positions. Returning to Merge restored its exact weights and predictions. The {len(fit)} runs took {sum(r['seconds'] for r in fit):,.1f} seconds of measurement time.",
            "",
            "| Block | Benefit | First half | Second half | Chosen | Single test |",
            "|---:|---:|---:|---:|---|---|",
            *(
                row(
                    i,
                    f"{value:+.6f}",
                    f"{left[i]:+.6f}",
                    f"{right[i]:+.6f}",
                    m.OTHER if choice[i] == 1 else m.LOCAL,
                    "yes" if i in m.strongest(benefits) else "no",
                )
                for i, value in enumerate(benefits)
            ),
            "",
        ]
    )
    if not m.RESULT.exists():
        return lines + ["The single-block tests and complete files are pending.", ""]
    scores = m.checked()
    checks = m.records(True)
    lines.extend(results(plan, {**t.summaries(), **scores}))
    lines.extend(
        [
            "Parameter counts and file sizes include the adapter. Memory sums reported GPU buffers. Times include loading the model for each measurement.",
            "",
            "| File | Panel | Parameters | Bytes | Buffers MiB | Seconds |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for record in checks:
        k, _, view = record["case"]
        if k in m.NEW:
            size = m.model(k).stat().st_size + m.out.source()[1].stat().st_size
            lines.append(
                row(
                    k,
                    view,
                    f"{m.out.PARAMS + m.s.b.t.t.fit.count(m.s.WIDE):,}",
                    f"{size:,}",
                    f"{sum(record['buffers'].values()):,.2f}",
                    f"{record['seconds']:,.2f}",
                )
            )
    return lines + [""]
