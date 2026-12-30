"""Report whole-puzzle teacher retention and cue sensitivity without a controller."""

from statistics import mean

import dense_alias_report as alias
import dense_whole as trial
from followups import row

d = trial.d


def paired(questions, outputs):
    if len(outputs) != len(questions) or len(questions) % 8 or not outputs:
        raise ValueError("Need two versions of every group")
    result = []
    for split in (0, 1):
        hits = []
        answers = []
        finished = []
        lengths = []
        for (uid, text, gold), (key, response, n, done, state, elapsed) in zip(
            questions[split::2], outputs[split::2], strict=True
        ):
            if uid != key:
                raise ValueError("Changed order")
            hits.append(done and response == gold)
            answers.append(response)
            finished.append(done)
            lengths.append(n)
        result.append(
            {
                "right": sum(hits),
                "wrong": sum(finished) - sum(hits),
                "timeout": len(hits) - sum(finished),
                "flips": alias.audit.solved(
                    [x for i, x in enumerate(hits) if i % 4 < 2], 2
                ),
                "stable": alias.audit.solved(
                    [x for i, x in enumerate(hits) if i % 4 >= 2], 2
                ),
                "complete": alias.audit.solved(hits, 4),
                "stopped": alias.audit.solved(finished, 4),
                "answers": answers,
                "tokens": sum(lengths),
            }
        )
    return result


def report():
    if not d.marker(d.STUDENT).exists():
        return []
    panel = d.s.checked()
    teacher = d.checked(d.TEACHER)
    gold = paired(panel, teacher)
    lines = []
    costs = []

    def add(label, results, baseline):
        for j, (current, reference) in enumerate(zip(results, gold, strict=True)):
            wins = current["complete"]
            before = baseline[j]["complete"]
            students = baseline[j]["answers"]
            changed = sum(
                x != y for x, y in zip(students, current["answers"], strict=True)
            )
            lines.append(
                row(
                    label,
                    alias.LABELS[j],
                    current["right"],
                    current["wrong"],
                    current["timeout"],
                    len(current["flips"]),
                    len(current["stable"]),
                    len(wins),
                    len(reference["complete"] & wins),
                    len(reference["complete"] - wins),
                    len(wins - before),
                    len(before - wins),
                    changed,
                    current["tokens"],
                )
            )

    add("120B", gold, gold)
    for size, order in trial.ORDER.items():
        baseline = None
        for k in order:
            if not trial.marker(size, k).exists():
                break
            outputs = trial.checked(size, k)
            values = paired(panel, outputs)
            if baseline is None:
                baseline = values
            label = f"{size} {k}"
            add(label, values, baseline)
            count = 3244981248 if size == trial.WIDE else trial.compact.n.SIZE
            path = trial.adapter(size, k)
            extra = (
                0
                if path is None
                else (
                    6144
                    if size == trial.SMALL
                    else 11520 * (2 if k == trial.SWAP else 1)
                )
            )
            size_bytes = trial.model(size).stat().st_size + (
                path.stat().st_size if path else 0
            )
            costs.append(
                row(
                    label,
                    f"{count + extra:,}",
                    f"{size_bytes:,}",
                    f"{sum(trial.costs(size, k).values()):,.2f}",
                    f"{sum(r[5] for r in outputs):.2f}",
                    f"{mean(r[2] for r in outputs):.1f}",
                )
            )
    return [
        "### Do the edited weights help on whole puzzles?",
        "",
        "In this [independent test](ACTIVATIONS.md#can-the-edited-student-solve-the-whole-puzzle-without-the-controller) each model generates one reply per original prompt. The limit is 768 tokens. The students reserve answer space. No controller splits the input or supplies proposed answers. Plain is the unedited file. Outcome uses the fitted truth weights. Shuffle uses the same objective with permuted winners. Swap adds the layer-22 change. Reopen checks every response, length and termination state against plain.",
        "",
        "Wrong counts finished incorrect answers, including formatting errors. Flip and stable require both answers under the corresponding rule. A group requires all four. Kept and missed use the teacher’s group wins in that presentation. Gained and lost compare with the plain file at that width. Changed counts individual answers that differ from plain. Two unfinished answers both count as empty.",
        "",
        "| File | Form | Right /68 | Wrong | Unfinished | Flip /17 | Stable /17 | Groups /17 | Kept | Missed | Gained | Lost | Changed | Tokens |",
        "|---|---|" + "---:|" * 12,
        *lines,
        "",
        "Parameters and bytes include the active adapter. The server reports the sum of model, compute, cache and adapter buffers. Elapsed time covers batched generation across both presentations. These figures exclude startup and do not estimate single-request latency.",
        "",
        "| File | Parameters | Bytes | Buffers MiB | Seconds /136 | Mean output tokens |",
        "|---|" + "---:|" * 5,
        *costs,
        "",
    ]
