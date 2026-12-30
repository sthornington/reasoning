"""Aggregate immediate 120B causal interventions and their independent student transfer."""

import math
from statistics import mean

import dense_cross_report as r
import dense_super_fit as f
import dense_super_lens as lens
from followups import row

s, p = f.teacher, f.p


def replicates(data, split, items):
    first, second = data["runs"]
    raw, other = first[s.REPLAY], second[s.REPLAY]

    def signed(z):
        return mean(v if q.yes else -v for q, v in zip(items, z, strict=True))

    pairs = [(raw, other), (first[s.OPEN], raw), (second[s.OPEN], other)]
    noise = max(abs(signed(a) - signed(b)) for a, b in pairs)
    summary = []
    for label, (a, b) in zip(
        ["Plain runs", "Repeat 1", "Repeat 2"], pairs, strict=True
    ):
        summary.append(
            row(
                label,
                s.drift(a, b),
                f"{max(abs(x - y) for x, y in zip(a, b, strict=True)):.4f}",
                f"{abs(signed(a) - signed(b)):.4f}",
            )
        )
    arms = s.conditions(split)[1:-1]
    answer = []
    checks = []
    for j, run in enumerate((first, second), 1):
        ref = signed(run[s.OPEN])
        drops = {k: ref - signed(run[k]) for k in arms}
        if split != p.FIT:
            checks.append(
                drops["remove"] > max(noise, drops["weak"], drops["scramble"])
            )
        answer.append(row(j, *[f"{drops[k]:.4f}" for k in arms]))
    status = (
        "Selection only."
        if not checks
        else (
            "Both repeats cleared the controls."
            if all(checks)
            else "At least one repeat failed to clear the controls."
        )
    )
    exact = all(s.drift(a, b) == 0 for a, b in pairs)
    return [
        "Unmodified decisions agreed in all three comparisons."
        if exact
        else "**Unmodified decisions varied on this panel.**",
        "",
        "| Comparison | Decisions changed | Largest score change | Absolute mean signed shift |",
        "|---|---:|---:|---:|",
        *summary,
        "",
        f"Signed margin drops for each repeat follow. {status}",
        "",
        "| Repeat | " + " | ".join(arms) + " |",
        "|---|" + "---:|" * 4,
        *answer,
        "",
    ]


def joint(scores):
    if not scores or len(scores) % 4 or not all(map(math.isfinite, scores)):
        raise ValueError("Expected complete finite score quartets")
    return [
        (a - b - c + d) / 4
        for a, b, c, d in zip(*(scores[i::4] for i in range(4)), strict=True)
    ]


def similarity(ref, effect):
    a, b = math.hypot(*ref), math.hypot(*effect)
    xy = lens.dot(ref, effect)
    if not a:
        return ("—",) * 3
    return (
        f"{xy / (a * b):.6f}" if b else "—",
        f"{b / a:.4f}",
        f"{math.dist(ref, effect) / a:.4f}",
    )


def alignment(data, split):
    scores = data["scores"]
    ref = joint(scores[s.OPEN])
    leader = data["pair"][0] + 1
    selected = (
        [(k, k) for k in s.conditions(split)[1:-1]]
        if split == p.FIT
        else [("remove", str(leader))]
    )
    for k, label in selected:
        change = joint([a - b for a, b in zip(scores[s.OPEN], scores[k], strict=True)])
        yield row(split, label, *similarity(ref, change))
    plain = [joint(run[s.REPLAY]) for run in data["runs"]]
    yield row(split, "Ordinary repeats", *similarity(*plain))


def alignment_table(rows):
    return [
        "### Did the intervention teach a different score?",
        "",
        "This exploratory comparison uses the 32 quartet contrasts on each panel. For each quartet take the difference between its two diagonal sums and divide by four. Compare this contrast in the intact teacher scores with the contrast in the change caused by removal. The intervention uses two-run averages. Ordinary repeats compare the two uninstrumented runs with each other to show typical variation.",
        "",
        "Cosine measures agreement after rescaling, which is how the two teaching targets enter the student fit. A value of one means the same direction. Scale is the ratio of the second vector’s length to the first. Distance is the length of their difference divided by the first length, before rescaling. A dash denotes an undefined ratio. A large drop in teacher accuracy can still give nearly the same training target as the ordinary answer scores.",
        "",
        "| Panel | Block or comparison | Cosine | Scale | Distance |",
        "|---|---|---:|---:|---:|",
        *rows,
        "",
    ]


def maps(panels, cfg):
    splits = {}
    lines = []
    rows = []
    for split, items in panels.items():
        if not s.marker(split).exists():
            break
        data = s.checked(cfg, panels, split)
        rows.extend(alignment(data, split))
        splits[split] = {s.OPEN: data["runs"][0][s.REPLAY]}
        scores = data["scores"]
        leader, weak = data["pair"]
        if split == p.FIT:
            lines.extend(
                [
                    "### Which teacher depths matter when two clues change?",
                    "",
                    f"The [intervention](ACTIVATIONS.md#which-parts-of-the-120b-teacher-carry-the-joint-decision) uses the local 120B Nemotron teacher. It selects block {leader + 1} for removal and block {weak + 1} as the weak comparison on calibration. Blocks are numbered from one. A number denotes removal of the joint part of the last prompt state after that block. Remove and Weak repeat the two selected interventions. Add doubles the joint contribution at the selected depth. Scramble subtracts a fixed permutation of its coordinates. Replay repeats the ordinary prompt after removing all hooks.",
                    "",
                    "The score is the log probability of YES minus that of NO. This is a forced choice without deliberation. Positive drop means that the intervention hurt the correct signed score on average. Gains and losses compare to intact. Ordered requires both true cases above both false ones within the same quartet. Groups counts quartets with every decision correct. The decision table uses scores averaged over two runs. Single-run effects and unmodified disagreements follow each table.",
                    "",
                    "This is the [repeated study](ACTIVATIONS.md#how-much-can-the-unchanged-teacher-vary). The exact teacher replay study failed. Each repeat compares the intact score captured with read-only hooks to the score after hook removal. Plain runs compares the two passes without hooks. The four interventions run in reverse order on the second repeat. A drop must exceed the weak and scrambled drops and the largest absolute mean signed shift in the three baseline comparisons.",
                    "",
                ]
            )
        base = scores[s.OPEN]
        distance = max(abs(a - b) for a, b in zip(base, scores[s.REPLAY], strict=True))
        lines.extend(
            [
                f"**{split.capitalize()}** took {data['seconds']:.2f} seconds after model startup. Largest score difference between the two-run intact and replay averages was {distance:.6g}.",
                "",
                "| Intervention | Domain | N | Signed margin | Drop | Right | Gained | Lost | Ordered | Groups |",
                "|---|---|" + "---:|" * 8,
            ]
        )
        for k in s.conditions(split):
            for name, ix in r.panels(items):
                if name != r.ALL and k not in (s.OPEN, "remove", str(leader + 1)):
                    continue
                ref, pre, _, _ = r.stats(items, base, ix)
                margin, hit, full, ordered = r.stats(items, scores[k], ix)
                lines.append(
                    row(
                        k,
                        name,
                        len(ix),
                        f"{margin:.4f}",
                        f"{ref - margin:.4f}",
                        len(hit),
                        len(hit - pre),
                        len(pre - hit),
                        ordered,
                        len(full),
                    )
                )
        lines.extend(["", *replicates(data, split, items)])
    return splits, lines, rows


def compare(items, scores, base, teacher, ix):
    _, original, prior, _ = r.stats(items, base, ix)
    _, ref, ref_full, _ = r.stats(items, teacher, ix)
    _, got, groups, ordered = r.stats(items, scores, ix)
    return [
        len(got),
        len(got - original),
        len(original - got),
        ordered,
        len(groups),
        len(groups - prior),
        len(prior - groups),
        len(ref & got),
        len(ref - got),
        len(ref_full & groups),
        len(ref_full - groups),
    ]


def matched(items, scores):
    ix = range(len(items))
    _, hits, groups, _ = r.stats(items, scores[f.CAUSE], ix)
    _, others, _, _ = r.stats(items, scores[f.CROSS], ix)
    wins = all(
        len(hits) > len(r.stats(items, scores[k], ix)[1])
        for k in (p.PLAIN, f.RAW, f.CROSS, f.RANDOM)
    )
    kept_count = len(groups) >= len(r.stats(items, scores[p.PLAIN], ix)[2])
    diff = [a - b for a, b in zip(scores[f.CAUSE], scores[f.CROSS], strict=True)]
    return (
        [
            f"{mean(map(abs, diff)):.4f}",
            len(items) - len(hits ^ others),
            len(hits - others),
            len(others - hits),
            "yes" if wins else "no",
            "yes" if kept_count else "no",
        ],
        wins and kept_count,
    )


def transfer(panels, reference):
    if not f.marker(f.RAW).exists():
        return []
    baseline = p.verified(p.PLAIN)
    meta = f.checked()
    results = {p.PLAIN: baseline}
    files = []
    for k in f.ORDER:
        if not f.marker(k).exists():
            break
        data = f.verified(k)
        results[k] = data
        files.append(
            row(
                k,
                meta.get(k, {}).get("params", 0),
                meta.get(k, {}).get("bytes", 0),
                f"{data['seconds']:.2f}",
            )
        )
    if set(reference) != set(p.SPLITS):
        raise ValueError("No paired teacher")
    lines = [
        "### Can a saved student use the teacher's response to an intervention?",
        "",
        "The [matched fits](ACTIVATIONS.md#can-a-measured-change-inside-the-teacher-teach-a-smaller-model) use the original compact model. Full learns the teacher's ordinary score, Contrast the part of that score depending on both cues, and Causal the corresponding part of the effect of removing their joint signal in the teacher. Shuffle moves causal targets among training groups with random signs. Reopen removes all changes and requires exact replay. Times include model loading and 512 single-question decisions. Reported sizes are additions to the 2,324,855,808 parameter compact base.",
        "",
        "| Edit | Added parameters | Added bytes | Seconds |",
        "|---|---:|---:|---:|",
        *files,
        "",
        "Gains and losses compare to the original compact model. Kept and missed count teacher successes in the first uninstrumented run, separately for individual decisions and complete groups. Each panel contains 128 questions with 32 per domain. These development comparisons allow no work tokens or tools.",
        "",
    ]
    pairs = {}
    for j, (split, items) in enumerate(panels.items()):
        lines.extend(
            [
                "| "
                + split.capitalize()
                + " | Domain | Right | Gained | Lost | Ordered | Groups | Gained groups | Lost groups | Kept | Missed | Kept groups | Missed groups |",
                "|---|---|" + "---:|" * 11,
            ]
        )
        scores = {
            k: [z[0] - z[1] for _, _, z in val["rows"][j * p.N : (j + 1) * p.N]]
            for k, val in results.items()
        }
        if p.t.RESET in scores and split in (p.A, p.B):
            pairs[split] = matched(items, scores)
        for k, row_scores in scores.items():
            for name, ix in r.panels(items):
                if name != r.ALL and (
                    split in (p.FIT, p.SAME) or k == p.t.RESET
                ):
                    continue
                lines.append(
                    row(
                        k,
                        name,
                        *compare(
                            items,
                            row_scores,
                            scores[p.PLAIN],
                            reference[split][s.OPEN],
                            ix,
                        ),
                    )
                )
        lines.append("")
    if pairs:
        passed = all(pairs[split][1] for split in (p.A, p.B))
        status = "passed" if passed else "failed"
        lines.extend(
            [
                "### Did the intervention improve on teaching from scores?",
                "",
                f"The causal edit {status} the predeclared test across both new styles. Reopening the original student reproduced the earlier scores. Error is the mean absolute difference between the causal and contrast edits in YES minus NO score. Same counts identical decisions out of 128. Each win column counts correct decisions the other edit missed.",
                "",
                "To pass on each style the causal edit had to beat the original student, full scores, contrast and shuffle in total correct decisions. It also had to solve at least as many complete groups as the original student. These are development results on immediate decisions.",
                "",
                "| Style | Error | Same | Causal wins | Contrast wins | Beat all four | Enough groups |",
                "|---|---:|---:|---:|---:|---|---|",
                *[row(split, *values) for split, (values, _) in pairs.items()],
                "",
            ]
        )
    return lines


def report():
    if not s.marker(p.FIT).is_file():
        return []
    panels = p.items()
    cfg = s.config(panels)
    snapshots, lines, rows = maps(panels, cfg)
    return [
        *lines,
        *lens.report(panels, cfg),
        *alignment_table(rows),
        *transfer(panels, snapshots),
    ]
