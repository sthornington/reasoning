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
                "solved": {i for i, hit in enumerate(hits) if hit},
                "finished": finished,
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
    formats = []
    costs = []

    def add(label, results, baseline):
        for j, (current, reference) in enumerate(zip(results, gold, strict=True)):
            wins = current["complete"]
            before = baseline[j]["complete"]
            students = baseline[j]["answers"]
            changed = sum(
                x != y for x, y in zip(students, current["answers"], strict=True)
            )
            legal = sum(
                done and answer in d.s.a.parse(question[1])[0]
                for question, answer, done in zip(
                    panel[j::2], current["answers"], current["finished"], strict=True
                )
            )
            right = current["solved"]
            if len(right) > legal:
                raise ValueError("Correct answer outside options")
            formats.append(
                row(
                    label,
                    alias.LABELS[j],
                    legal,
                    len(right),
                    legal - len(right),
                    sum(current["finished"]) - legal,
                    current["timeout"],
                    len(right - baseline[j]["solved"]),
                    len(baseline[j]["solved"] - right),
                    len(reference["solved"] & right),
                    len(reference["solved"] - right),
                )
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
        "A listed answer is one of the four options after trimming outside whitespace. Invalid includes any other finished reply, including an empty string. The first four outcome categories after Listed partition all 68 questions. Here gains and losses count individual answers against the unedited model at the same width. Teacher kept and missed count individual teacher successes.",
        "",
        "| File | Form | Listed | Correct | Wrong option | Invalid | Unfinished | Gained | Lost | Teacher kept | Teacher missed |",
        "|---|---|" + "---:|" * 9,
        *formats,
        "",
        "Parameters and bytes include the active adapter. The server reports the sum of model, compute, cache and adapter buffers. Elapsed time covers batched generation across both presentations. These figures exclude startup and do not estimate single-request latency.",
        "",
        "| File | Parameters | Bytes | Buffers MiB | Seconds /136 | Mean output tokens |",
        "|---|" + "---:|" * 5,
        *costs,
        "",
    ]


def work_changes(pairs):
    """Compare whole sets of four changes with both ways of naming options."""
    if (
        len(pairs) != 2
        or not pairs[0]
        or len(pairs[0]) % 4
        or len(pairs[0]) != len(pairs[1])
    ):
        raise ValueError("Incomplete paired comparison")
    delta = [sum(sum(v[i : i + 4]) for v in pairs) for i in range(0, len(pairs[0]), 4)]
    if any(x not in {-1, 0, 1} for v in pairs for x in v):
        raise ValueError("Expected differences of binary outcomes")
    return (
        sum(v > 0 for v in delta),
        sum(v < 0 for v in delta),
        delta.count(0),
        sum(delta),
    )


def options():
    import dense_option_replay as p

    if not p.marker(p.ORDER[0]).is_file():
        return []
    panel = d.s.checked()
    gold = paired(panel, d.checked(d.TEACHER))
    lines = []
    costs = []
    groups_by_file = []
    for k in p.ORDER:
        if not p.marker(k).is_file():
            break
        native = paired(panel, trial.checked(p.SIZE, k))
        data = p.checked(k)
        costs.append(row(k, *[f"{t:.2f}" for t in data["seconds"]]))
        diffs = []
        for j, name in enumerate(alias.LABELS[:2]):
            qs = panel[j::2]
            opts = [p.options(text) for _, text, _ in qs]
            labels = [v.index(z[2]) for v, z in zip(opts, qs, strict=True)]
            invalid = {
                i
                for i, (v, y) in enumerate(zip(opts, native[j]["answers"], strict=True))
                if y not in v
            }
            prior = native[j]["solved"]
            for field, mode in ((2, "Immediate"), (3, "With work")):
                values = [z[field][0] for z in data["rows"][j::2]]
                flags = [v == a for v, a in zip(values, labels, strict=True)]
                solved = {i for i, b in enumerate(flags) if b}
                if field == 2:
                    immediate = solved
                else:
                    diffs.append(
                        [int(b) - int(i in immediate) for i, b in enumerate(flags)]
                    )
                groups = alias.audit.solved(flags, 4)
                lines.append(
                    row(
                        k,
                        name,
                        mode,
                        len(solved),
                        len(solved & invalid),
                        len(solved - prior),
                        len(prior - solved),
                        len(solved - immediate),
                        len(immediate - solved),
                        len(solved & gold[j]["solved"]),
                        len(gold[j]["solved"] - solved),
                        len(groups),
                        len(groups & gold[j]["complete"]),
                    )
                )
        groups_by_file.append(row(k, *work_changes(diffs)))
    return [
        "### Did restricting the final answer recover any teacher wins?",
        "",
        "The [format check](ACTIVATIONS.md#did-answer-formatting-hide-successful-reasoning) first replays the compact model’s original answers, lengths and termination states. Immediate ends the work field at the start. With work keeps the model’s earlier work up to its first closing token. Both allow only the four options listed on the original puzzle. They do not supply steps, evidence or a candidate answer.",
        "",
        "Rescued counts correct responses where the unrestricted answer did not match any listed option. Gains and losses first compare to unrestricted output. Work gains and losses compare to the immediate constrained response. Teacher kept and missed count individual questions. Groups require four correct answers.",
        "",
        "| File | Form | Mode | Right /68 | Rescued | Gain | Loss | Work gain | Work loss | Teacher kept | Teacher missed | Groups /17 | Teacher groups kept |",
        "|---|---|---|" + "---:|" * 10,
        *lines,
        "",
        "Each underlying puzzle contributes four variants with letters and the same four with names. Compare the total correct out of eight with work to the total without work. The 136 questions share 17 underlying puzzles.",
        "",
        "| File | Puzzles better | Worse | Tied | Net answers gained |",
        "|---|---:|---:|---:|---:|",
        *groups_by_file,
        "",
        "Seconds for all 136 prompts exclude server startup. Replay uses batches. The two constrained branches run serially with prompt caching disabled and include the cost of reading each prefix.",
        "",
        "| File | Replay seconds | Immediate seconds | With work seconds |",
        "|---|---:|---:|---:|",
        *costs,
        "",
    ]
