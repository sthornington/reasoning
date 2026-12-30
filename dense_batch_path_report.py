"""Publish aggregate greedy comparisons and the cost of separate prompt processing."""

from statistics import median

import dense_batch_path as p
from followups import row

LABELS = {
    (0, 1): "Grouped, reverse",
    (0, 2): "Grouped, shuffle",
    (0, 3): "Grouped to separate",
    (0, 4): "Grouped to separate reverse",
    (0, 5): "Grouped to separate shuffle",
    (3, 4): "Separate, reverse",
    (3, 5): "Separate, shuffle",
}


def summary(rows):
    changed = [v for v in rows if v[1]]
    gaps = [v[4] for v in changed]
    first = [v[2] for v in changed]
    return (
        sum(r[0] for r in rows),
        sum(r[3] for r in rows),
        sum(r[1] for r in rows),
        len(changed),
        first.count(1),
        f"{median(first):g}" if first else "–",
        f"{median(gaps):.6g}" if gaps else "–",
        f"{max(v[6] for v in rows):.6g}",
        f"{max(v[5] for v in rows):.6g}",
    )


def times(values, solo):
    # Pair the warm replay with both changes. Exclude both initial launches.
    ids = (9, 4, 5) if solo else (6, 1, 2)
    pairs = [values[str(j)] for j in ids]
    prompt = median(z[0] for z in pairs)
    work = median(z[1] for z in pairs)
    return (prompt, work, median(sum(z) for z in pairs))


def report():
    rows, costs = [], []
    for arm in p.b.ARMS:
        for draw in p.DRAWS:
            if not p.marker(arm, draw).exists():
                continue
            data = p.checked(arm, draw)
            for x, y in p.COMPS:
                values = data["pairs"][p.tag(x, y)]
                rows.append(row(arm, draw, LABELS[x, y], *summary(values)))
            g, s = (times(data["times"], solo) for solo in (False, True))
            costs.append(
                row(arm, draw, *(f"{v:.3f}" for v in (*g, *s)), f"{s[2] / g[2]:.2f}")
            )
    if not rows:
        return []
    return [
        "### Where did batching first change a greedy decision?",
        "",
        "The [fixed-history check](ACTIVATIONS.md#can-we-isolate-request-order-effects-before-the-model-generates-different-work) uses 24 questions on each of two draws, with two pairs per unaided skill. The native runner clears the cache before each group of 12. Grouped reads all 12 prompts together. Separate reads one at a time. Both then process the next tokens in parallel. Reverse changes positions within a group. Shuffle also changes group membership.",
        "",
        "The original grouped run supplies a fixed history through at most 96 decisions per question. We stop scoring after the first work closure or termination. Completed lanes receive ignored tokens to keep the decode width fixed. Reopening each original condition must reproduce every scored winner and the two highest scores. No work tokens are saved.",
        "",
        "Scores counts positions where the winner or either of the two highest scores changed. Choices counts positions where the winning token changed. Affected counts questions with any such change. First counts questions with a change at the very first decision. Step is the median position of the first changed choice among affected questions. Gap is the median lead over the runner-up on the left side of the comparison at that position. A dash means no changed choices. The final columns give the largest absolute difference in winning score at the first position and anywhere on the fixed history.",
        "",
        "Rows starting with Grouped compare against the original greedy trajectory. In the two rows starting with Separate, both sides use the original grouped history. Neither side has to generate that history independently. These rows test numerical stability. They cannot establish answer quality or identify the cause of every difference in the separate server runs.",
        "",
        "| File | Draw | Comparison | Positions | Scores | Choices | Affected /24 | First /24 | Step | Gap | Peak at start | Peak overall |",
        "|---|---:|---|" + "---:|" * 9,
        *rows,
        "",
        "Times in seconds cover 24 prompts and 95 subsequent batched decode steps per group. They include score checks. Totals are medians over reversed, shuffled and replay runs, excluding the initial launch of each mode. The ratio divides the separate total by the grouped total. This timing includes ignored positions and excludes server startup and cache clearing.",
        "",
        "| File | Draw | Group prompt | Group decode | Group total | Separate prompt | Separate decode | Separate total | Ratio |",
        "|---|" + "---:|" * 8,
        *costs,
        "",
    ]
