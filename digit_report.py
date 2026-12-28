"""Aggregate digit classifiers and deployment interventions without exposing examples."""

import digit_edit as e
import digit_read as f
from followups import row


def totals(blocks):
    return [sum(v) for v in zip(*blocks, strict=True)]


def table(result):
    lines = [
        "## Can the students identify a digit from their own activations?",
        "",
        "The [single-question readout](ACTIVATIONS.md#can-the-model-recover-a-digit-without-a-matching-donor) fits a separate ten-way linear classifier at each position and layer. All fits use 400 training questions. Each of the two test depths contributes 100 subtraction and 100 addition questions. The input and target digits occur together exactly once in each block of 100. Random guessing averages 40 of 400. The classifiers see one question at a time and have no access to the last answer digit.",
        "",
        "Question stops at the prompt. Work includes the reference calculation but no answer. Prefix adds all earlier digits of the answer. The ordinary model prediction uses this same prefix and the entire vocabulary. The earlier swap [chose its signal using the answer](reports/cognition.md#can-the-same-answer-signal-move-between-unrelated-problems). Its questions differ from these.",
        "",
        "| Student | Readout | Subtract 4 /100 | Add 4 /100 | Subtract 6 /100 | Add 6 /100 | Total /400 | Both /200 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    widths = (("wide", "2.69B"), ("small", "1.71B"))
    for key, name in widths:
        data = result[key]
        records = {"Model, prefix": data["natural"]}
        for i in (20, 21):
            for pos in f.POSITIONS:
                records[f"Layer {i}, {pos}"] = data["layers"][i][pos]["answer"]
        for label, values in records.items():
            lines.append(row(name, label, *(v[0] for v in values), *totals(values)))
    lines += [
        "",
        "### What can a linear classifier recover at each layer?",
        "",
        "The three numbers per cell count correct predictions of the final operand digit, the final answer digit and the final answer digit with training labels shuffled. Each number is out of 400. The layer numbers start at zero. Looking across all layers is exploratory. The probes on the inputs to the down projections show which representations a fitted classifier can use.",
        "",
        "| Layer | 2.69B question | 2.69B work | 2.69B prefix | 1.71B question | 1.71B work | 1.71B prefix |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i in range(f.r.N):
        cells = []
        for key, _ in widths:
            for pos in f.POSITIONS:
                values = result[key]["layers"][i][pos]
                cells.append(
                    " / ".join(
                        str(totals(values[k])[0])
                        for k in ("input", "answer", "shuffled")
                    )
                )
        lines.append(row(i, *cells))
    return [*lines, ""]


def interventions(data):
    lines = [
        "## Can the four layers use an answer signal learned from training alone?",
        "",
        "The [fixed-size weight edits](ACTIVATIONS.md#can-a-fixed-size-edit-use-the-models-own-prediction) fit one average response per answer digit from separate 2.69B calibration examples. The offset control shifts the digit by five modulo ten. The opposite control negates the change. The 1.71B student receives the known calculation and earlier digits. It must predict the last digit from its own activations. No paired examples or wider model are available at test time.",
        "",
        "Last applies the new weights only at the final position. All applies them to every position and checks the answer after export and reload. Both requires the correct last digit on each member of a pair. Each file keeps the original adapter size. The [standalone reasoning and game tests](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) and [tool tests](reports/cognition.md#did-calculation-training-preserve-tool-decisions-at-24-tokens) assess the exported versions.",
        "",
        "| File | Positions | Subtract 4 /100 | Add 4 /100 | Subtract 6 /100 | Add 6 /100 | Total /400 | Both /200 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def entry(name, scope, vals):
        return row(name, scope, *(v[0] for v in vals), *totals(vals))

    lines.append(entry("1.71B trained steps", "Unedited", data["parent"]))
    for k, name in e.FILES.items():
        for scope in ("last", "all"):
            lines.append(entry(name, scope.title(), data["edits"][k][scope]))
    return [*lines, ""]


def report():
    if not f.DONE.exists():
        return []
    lines = table(f.checked())
    if e.DONE.exists():
        lines += interventions(e.checked())
    return lines
