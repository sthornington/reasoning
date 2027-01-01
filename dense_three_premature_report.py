"""Trace empty output to token position and block, with independent generation controls."""

from dense_three_group_screen import GROUP  # isort: skip

from statistics import median

import dense_three_first_block as first
import dense_three_narrow_report as previous
import dense_three_prompt_swap as swap
import dense_three_reallocate as move
from dense_channel_report import table
from followups import row

probe = first.stop
TITLE = "**What made the compressed student stop before answering?**"
ANCHOR = "what-made-the-compressed-student-stop-before-answering"


def milestones():
    yield probe.READY
    yield first.READY
    yield move.READY
    yield swap.READY


def rates(records, reference):
    delta = [stop - max(yes, no) for _, _, _, stop, yes, no in records]
    return (
        sum(raw == probe.STOP for raw, *_ in records),
        sum(k == probe.STOP for _, k, *_ in records),
        sum(k in (probe.YES, probe.NO) for _, k, *_ in records),
        sum(x > 0 for x in delta),
        f"{median(delta):+.2f}",
        sum(
            k == seq[0] for (_, k, *_), (seq, _) in zip(records, reference, strict=True)
        ),
    )


def position():
    if not probe.READY.exists():
        return []
    probe.mask.checked()
    probe.checked(probe.RESET)
    physical = probe.pilot.results(probe.CUT)[0]
    rows = [row(a, *rates(probe.checked(a), physical)) for a in probe.ORDER[:-1]]
    return [
        "First decoded token on the 64 pilot questions. Whole suppresses the same 106 groups as the physical export. Past limits this to earlier prompt positions, Last to the final position. Lower covers blocks 0 through 5 and Upper covers blocks 6 through 12 at all positions. Restoring the original reproduced every measured score and token.",
        "",
        "Raw stop counts winning stop tokens before the output rule. Stop and Code count first tokens after it. Above counts cases where stop scored above both permitted codes. Margin is the median logit difference between stop and the stronger code. Match compares only the first token against the physical cut.",
        "",
        *table("Scope/Raw stop/Stop/Code/Above/Margin/Match", rows, 1),
    ]


def scores(qs, raw):
    texts = [(s, tokens[-1] == probe.STOP) for tokens, s in raw]
    valid = sum(
        done and bool(previous.response(q, s))
        for q, (s, done) in zip(qs, texts, strict=True)
    )
    return (
        previous.hits(qs, texts),
        valid,
        sum(tokens[0] == probe.STOP for tokens, _ in raw),
    )


def layer():
    if not first.READY.exists():
        return []
    first.stage().results(first.RESET)
    plans = first.plans(first.fit.checked()["selected"])
    idx = first.selection()
    qs = [first.data.questions()[i] for i in idx]
    teacher = first.data.reference().checked()["rows"]
    target = previous.hits(qs, [(teacher[i][1], teacher[i][3]) for i in idx])
    results = {a: scores(qs, first.stage().results(a)[0]) for a in first.ORDER[:-1]}
    parent = results[first.BASE][0]
    rows, contrasts = [], []
    for a, (hits, valid, stopped) in results.items():
        rows.append(
            row(
                a,
                len(plans[a]),
                len(hits),
                len(target),
                len(hits & target),
                len((parent - hits) & target),
                len((hits - parent) & target),
                valid,
                stopped,
            )
        )
    for n in first.BUDGETS:
        full, later = (results[a + str(n)][0] for a in ("full", "later"))
        contrasts.append(
            row(
                n,
                len(later - full),
                len(full - later),
                len((later - full) & target),
                len((full - later) & target),
            )
        )
    return [
        f"Independent generation on 32 other prompts from eight scenarios. Each group has {GROUP} channels. First suppresses just the eleven groups in block zero. Full applies the complete selection. Later spares block zero and changes nothing else. The original reproduced exactly after rollback.",
        "",
        "Teacher is the direct 120B result. Kept, Lost and New count teacher successes, with changes measured against the intact student. Valid requires a finished reply using the requested code. Stop counts immediate termination.",
        "",
        *table("Scope/Groups/Right/Teacher/Kept/Lost/New/Valid/Stop", rows, 1),
        "Matched effect of sparing block zero. The two teacher columns restrict the same transitions to teacher successes.",
        "",
        *table(
            "Full groups/Recovered/Lost/Teacher recovered/Teacher lost", contrasts, 1
        ),
    ]


def report():
    parts = position() + layer()
    if not parts:
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "The position and block interventions leave the files intact and save zero deployment bytes.",
        "",
        *parts,
        *allocation(),
        *exchanges(),
    ]


def paired(qs, replies):
    """Separate a constant valid answer from a reversed response or a missing one."""
    grid = {}
    for q, (text, done) in zip(qs, replies, strict=True):
        key = (q.group, q.code, q.side, q.direction)
        expected = previous.response(q, q.answer)
        if key in grid or expected != (1 if q.side == q.direction else -1):
            raise ValueError("Changed counterfactual cell")
        grid[key] = expected * previous.response(q, text) if done else 0
    groups = {q.group for q in qs}
    if len(groups) != 8 or len(grid) != 96:
        raise ValueError("Incomplete matched pilot")
    counts = [0] * 10
    for group in groups:
        complete = 0
        for code in ("word", "ab", "ba"):

            def outcome(side, rule, group=group, code=code):
                return grid[group, code, side, rule]

            for i in (0, 1):
                for k, pair in enumerate(
                    ((outcome(0, i), outcome(1, i)), (outcome(i, 0), outcome(i, 1)))
                ):
                    slot = (
                        3
                        if 0 in pair
                        else 2
                        if pair[0] != pair[1]
                        else int(pair[0] < 0)
                    )
                    counts[4 * k + slot] += 1
            complete += int(all(outcome(s, r) == 1 for s in (0, 1) for r in (0, 1)))
        counts[8] += complete
        counts[9] += int(complete == 3)
    return counts


def allocation():
    if not move.READY.exists():
        return []
    z = move.stage()
    z.results(move.RESET)
    doc = move.fit.checked()
    idx = move.selection()
    qs = [move.data.questions()[i] for i in idx]
    teacher = move.data.reference().checked()["rows"]
    target = previous.hits(qs, [(teacher[i][1], teacher[i][3]) for i in idx])
    from dense_three_crossed_thinking import DEST, EXAM, requests, stage

    paired_rows = [
        row("direct", *paired(qs, [(teacher[i][1], teacher[i][3]) for i in idx]))
    ]
    if DEST.exists():
        longer = stage().checked(EXAM)["rows"]
        if [q.uid for q in requests(move.data.questions(), teacher)] != [
            r[0] for r in longer
        ]:
            raise ValueError("Teacher prompt order changed")
        paired_rows.append(
            row("long", *paired(qs, [(longer[i][1], longer[i][3]) for i in idx]))
        )
    rows, contrasts, hits = [], [], {}
    for a in move.ORDER[:-1]:
        raw, _, sec, rss = z.results(a)
        hits[a], valid, stopped = scores(qs, raw)
        paired_rows.append(
            row(a, *paired(qs, [(s, t[-1] == probe.STOP) for t, s in raw]))
        )
        baseline = a if a == move.BASE else "paired" + str(move.EDITS[a][1])
        ref = doc["files"][baseline]
        cost = ref["bytes"] + move.fit.head(baseline).stat().st_size
        by_code = [
            sum(qs[i].code == code for i in hits[a]) for code in ("word", "ab", "ba")
        ]
        n = len(qs) + len(move.prior.bridge.d.source.repeats(len(qs)))
        rows.append(
            row(
                a,
                cost,
                ref["parameters"],
                len(hits[a]),
                len(target),
                len(hits[a] & target),
                valid,
                stopped,
                *by_code,
                f"{rss:.1f}",
                f"{1000 * sec / n:.2f}",
            )
        )
    for n in move.BUDGETS:
        for after, before in (
            ("spared", "paired"),
            ("shuffled", "random"),
            ("spared", "shuffled"),
        ):
            a, b = after + str(n), before + str(n)
            gained, lost = hits[a] - hits[b], hits[b] - hits[a]
            contrasts.append(
                row(
                    a,
                    b,
                    len(gained),
                    len(lost),
                    len(gained & target),
                    len(lost & target),
                )
            )
    return [
        "Physical reallocation on 96 questions from eight different scenarios. Spared and Shuffled protect block zero at the same deployment size as Paired and Random. Shuffled and Random use the same seeded order within each layer. All versions use the same output file. Reopening the original reproduced its tokens and comparison values.",
        "",
        "Teacher counts short-budget 120B successes. Code columns count correct answers out of 32. RSS is peak host memory in MiB. Time is milliseconds per input including repeat controls and tracing. Empty replies can lower this time.",
        "",
        *table(
            "File/Total bytes/Parameters/Right/Teacher/Kept/Valid/Stop/Word/AB/BA/RSS/Time",
            rows,
            1,
        ),
        "Changes on identical questions. The last two columns count only direct teacher successes.",
        "",
        *table("After/Before/Gained/Lost/Teacher gained/Teacher lost", contrasts, 2),
        "Exploratory check of the same replies. Each half has 48 pairs where both correct answers must differ. Input changes the decisive fact and Rule reverses the question. Each pair has both answers correct, both reversed, the same valid answer twice, or at least one missing or invalid reply. Four requires both inputs under both rules, out of 24 sets. All requires all three answer codes, out of eight scenarios. The longer teacher had extra reasoning time.",
        "",
        *table(
            "File/Input right/Reversed/Same/Invalid/Rule right/Reversed/Same/Invalid/Four/All",
            paired_rows,
            1,
        ),
    ]


def linked(qs, hits):
    right = {
        (q.group, q.code, q.direction, q.side) for i, q in enumerate(qs) if i in hits
    }
    pairs = {(g, c, r) for g, c, r, s in right if (g, c, r, 1 - s) in right}
    sets = {(g, c) for g, c, r in pairs if (g, c, 1 - r) in pairs}
    return pairs, sets


def exchanges():
    if not swap.READY.exists():
        return []
    swap.checked(swap.RESET)
    idx = move.selection()
    qs = [move.data.questions()[i] for i in idx]
    teacher = move.data.reference().checked()["rows"]
    target = previous.hits(qs, [(teacher[i][1], teacher[i][3]) for i in idx])
    rows, overlaps = [], []
    intact = swap.checked(swap.BASE)[0]
    original = scores(qs, intact)[0]
    ref_pairs, ref_sets = linked(qs, original)
    for a in swap.ORDER[:-1]:
        recipient = swap.ARMS[a][0]
        old = move.stage().results(recipient)[0]
        raw = swap.checked(a)[0]
        base = scores(qs, old)[0]
        hits, valid, stop = scores(qs, raw)
        summary = paired(qs, [(s, t[-1] == probe.STOP) for t, s in raw])
        pairs, sets = linked(qs, hits)
        if len(pairs) != summary[0] or len(sets) != summary[8]:
            raise ValueError("Inconsistent linked answers")
        overlaps.append(
            row(
                a,
                len(ref_pairs & pairs),
                len(ref_pairs - pairs),
                len(pairs - ref_pairs),
                len(ref_sets & sets),
                len(ref_sets - sets),
                len(sets - ref_sets),
                len(original - hits),
                len(hits - original),
                sum(x == y for x, y in zip(raw, intact, strict=True)),
            )
        )
        rows.append(
            row(
                a,
                recipient,
                len(hits),
                len(hits & target),
                len((hits - base) & target),
                len((base - hits) & target),
                valid,
                stop,
                summary[0],
                summary[4],
                summary[8],
                sum(x != y for x, y in zip(raw, old, strict=True)),
            )
        )
    return [
        "Diagnostic swaps on the same 96 inputs. Self supplies the narrower file’s own block 13 comparison. Supply replaces it with the original student’s value. Reverse supplies the compressed value to the original. Opposite uses the original value from a paired question with the decisive input changed. The substitution affects only the first generated token. Every intervention reproduced the recipient’s own measured comparison before replacement. The original and self controls reproduced their exact replies.",
        "",
        "Gains and losses count direct teacher successes relative to the recipient alone. Input and Rule count pairs correct on both sides. Changed counts different token records. Using a second student makes these diagnostics unsuitable for deployment scores.",
        "",
        *table(
            "Swap/Recipient/Right/Kept/Gained/Lost/Valid/Stop/Input/Rule/Four/Changed",
            rows,
            2,
        ),
        "Identity check relative to the intact student. Pairs require both sides of a decisive input change. Sets also require both rules. New and Lost compare exact cases. Same counts identical token records.",
        "",
        *table(
            "Swap/Pairs kept/Lost/New/Sets kept/Lost/New/Answers lost/New/Same",
            overlaps,
            1,
        ),
    ]
