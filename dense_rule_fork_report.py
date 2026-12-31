"""Aggregate layer and work-prefix interventions at the first count-sensitive step."""

import random
from collections import defaultdict
from statistics import fmean, median

import dense_rule_deadline as deadline
import dense_rule_fork as f
from followups import row

r = f.r
TITLE = "### Which layers carry one changed word into the calculation?"
SPAN_TITLE = "### When does the earlier calculation start to control the answer?"
SEED = 869297
ARMS = (r.COMMON, r.LOCAL, r.DUAL)


def split(qs):
    if len(qs) != f.N:
        raise ValueError("Unexpected panel size")
    domains = defaultdict(list)
    for j in range(0, len(qs), 4):
        d = qs[j].domain
        if any(x.domain != d for x in qs[j : j + 4]):
            raise ValueError("Mixed quartet")
        domains[d].append(j // 4)
    if sorted(map(len, domains.values())) != [28, 28]:
        raise ValueError("Unbalanced structures")
    rng = random.Random(SEED)
    discovery = set()
    for name in sorted(domains):
        discovery.update(rng.sample(domains[name], 14))
    return discovery, set(range(56)) - discovery


def population(data, groups):
    pairs = [i for i in range(0, len(data), 2) if i // 4 in groups]
    forks = [i for i in pairs if data[i][1] >= 0]

    def match(i, test, side):
        return all(data[j][3][test][0] == side for j in (i, i + 1))

    clean = [i for i in forks if match(i, 0, 0)]
    eligible = [i for i in clean if match(i, 1, 1)]
    return pairs, forks, clean, eligible


def effect(data, pairs, site):
    changes = defaultdict(list)
    hits = silenced = 0
    for i in pairs:
        for j in (i, i + 1):
            obs = data[j][3]
            side, margin = obs[3 + 2 * site]
            changes[i // 4].append(margin - obs[0][1])
            hits += side == 1
            silenced += obs[4 + 2 * site][0] != 0
    return [fmean(v) for v in changes.values()], hits, silenced


def select(data, pairs):
    if not pairs:
        return []
    result = []
    for offset, branch in enumerate(("attention", "feed-forward")):
        scores = {k: fmean(effect(data, pairs, k)[0]) for k in range(offset, 52, 2)}
        high = max(scores, key=scores.get)
        quiet = min((k for k in scores if k != high), key=lambda k: abs(scores[k]))
        for k, rank in ((high, "largest"), (quiet, "quiet")):
            result.append((branch, rank, k, scores[k]))
    return result


def interval(changes):
    if not changes:
        return "–", "–"
    point = f"{fmean(changes):+.4f}"
    if len(changes) < 2:
        return point, "–"
    rng = random.Random(SEED + 1)
    scores = sorted(fmean(rng.choices(changes, k=len(changes))) for _ in range(2000))
    return point, f"{scores[49]:+.4f} to {scores[1949]:+.4f}"


def by_result(qs, data, eligible, repeated, picks):
    # Freeze the layer selection before inspecting final decisions.
    solved = {
        i
        for i in eligible
        if all(
            data[j][0][2]
            and data[j][0][0].strip().casefold() == qs[j].answer.casefold()
            for j in (i, i + 1)
        )
    }
    for group, include in (("all", set(eligible)), ("both teacher runs", repeated)):
        if include is None:
            continue
        for label, keep in (("solved", True), ("missed", False)):
            pairs = [i for i in eligible if i in include and (i in solved) == keep]
            for branch, _, k, _ in picks:
                changes, swapped, _ = effect(data, pairs, k)
                yield [
                    group,
                    label,
                    branch,
                    k // 2,
                    len(pairs),
                    2 * len(pairs),
                    swapped,
                    f"{fmean(changes):+.4f}" if changes else "–",
                ]


def solved_pairs(qs, teacher, data):
    def correct(j):
        pred = data[j][0]
        return (
            pred[2]
            and pred[0].strip().casefold() == qs[j].answer.casefold() == teacher[j]
        )

    shared = [i for i in range(0, len(qs), 2) if correct(i) and correct(i + 1)]
    return shared, [i for i in shared if data[i][1] >= 0]


def paired_change(a, b, ids):
    """Compare two arms on identical directions, resampling whole quartets."""
    if not (a | b) <= ids or not ids:
        raise ValueError("No matched choices")
    groups = defaultdict(list)
    for j in sorted(ids):
        groups[j // 4].append(int(j in a) - int(j in b))
    blocks = [(sum(x), len(x)) for x in groups.values()]
    net = 100 * (len(a) - len(b)) / len(ids)
    ci = "–"
    if len(blocks) > 1:
        rng = random.Random(SEED + 2)
        samples = []
        for _ in range(2000):
            totals, sizes = zip(*rng.choices(blocks, k=len(blocks)), strict=True)
            samples.append(100 * sum(totals) / sum(sizes))
        samples.sort()
        ci = f"{samples[49]:+.1f} to {samples[1949]:+.1f}"
    return [
        len(groups),
        len(ids),
        len(a),
        len(b),
        len(a - b),
        len(b - a),
        f"{net:+.1f}",
        ci,
    ]


def control_quality(qs, teacher, data):
    _, pairs = solved_pairs(qs, teacher, data)
    ids = [j for i in pairs for j in (i, i + 1)]
    if not ids:
        return None
    left, right = zip(*(data[j][3] for j in ids), strict=True)
    mismatch = [abs(a - b) for a, b in zip(left, right, strict=True)]
    halves = [(data[j][2] + 1) // 2 for j in pairs]
    return [
        len(ids),
        f"{fmean(left):.3f}",
        f"{fmean(right):.3f}",
        f"{median(mismatch):.3f}",
        sum(x <= 0.25 for x in mismatch),
        sum(x <= 0.5 for x in mismatch),
        min(halves),
        max(halves),
    ]


def span_comparisons(qs, teacher, data):
    _, pairs = solved_pairs(qs, teacher, data)
    ids = {j for i in pairs for j in (i, i + 1)}
    if not ids:
        return
    scores = {}
    for k, mode in enumerate(f.MODES):
        scores[mode] = {
            j
            for j in ids
            if data[j][4 + k][2]
            and data[j][4 + k][0].strip().casefold() == qs[j ^ 1].answer.casefold()
        }
    for a, b in (("first", "control"), ("sixteen", "first"), ("half", "first")):
        yield [a, b, *paired_change(scores[a], scores[b], ids)]


def span_results(qs, teacher, data):
    def name(j):
        return qs[j].answer.casefold()

    shared, pairs = solved_pairs(qs, teacher, data)
    if not pairs:
        return len(shared), [], None
    match = fmean(abs(data[j][3][0] - data[j][3][1]) for i in pairs for j in (i, i + 1))
    result = []
    for k, mode in enumerate(f.MODES):
        lengths = []
        own = other = both = intact = 0
        for i in pairs:
            left = data[i][2]
            lengths.append([1, 1, min(16, left), (left + 1) // 2][k])
            changed = kept = 0
            for j in (i, i + 1):
                ans = data[j][4 + k]
                pred = ans[0].strip().casefold() if ans[2] else ""
                changed += pred == name(j ^ 1)
                kept += pred == name(j)
            other += changed
            own += kept
            both += changed == 2
            intact += kept == 2
        result.append(
            [
                mode,
                len(pairs),
                median(lengths),
                own,
                other,
                2 * len(pairs) - own - other,
                intact,
                both,
            ]
        )
    return len(shared), result, match


def report():
    if not all(f.paths(method)[1].exists() for method in f.METHODS):
        return []
    lines = [
        TITLE,
        "",
        "The [first difference test](ACTIVATIONS.md#at-what-point-does-a-single-changed-word-affect-the-calculation) compares two independent calculations up to their first different work token. Each prompt pair differs only in the required number of true statements. Common uses Self with a fixed start. Local and Dual choose their own start. Each row uses whole groups of four questions from the development draw.",
        "",
    ]
    if not f.marker(f.SITE, r.COMMON).exists():
        return lines + ["The layer measurements are pending.", ""]
    panel = f.g.study()
    split_sets = split(panel[0])
    cover, table, outcomes, spans, notes, comparisons = [], [], [], [], [], []
    quality = []
    repeated = None
    if deadline.DONE.exists():
        first = f.g.teacher(panel)
        second = deadline.checked(panel)[0]
        repeated = {
            i
            for i in range(0, len(first), 2)
            if all(
                first[j] == second[j] == panel[0][j].answer.casefold()
                for j in (i, i + 1)
            )
        }
    picks = []
    for arm in ARMS:
        if not f.marker(f.SITE, arm).exists():
            continue
        data = f.checked(f.SITE, arm, panel)
        for part, ids in zip(("discovery", "check"), split_sets, strict=True):
            pairs, forks, clean, eligible = population(data, ids)
            ff = sum(all(data[j][3][2][0] == 1 for j in (i, i + 1)) for i in eligible)
            cover.append(
                row(
                    arm,
                    part,
                    len(pairs),
                    len(forks),
                    median(data[i][1] for i in forks) if forks else "–",
                    len(clean),
                    len(eligible),
                    ff,
                )
            )
            if part == "discovery":
                if arm == r.COMMON:
                    picks = select(data, eligible)
                continue
            outcomes.extend(
                row(arm, *values)
                for values in by_result(panel[0], data, eligible, repeated, picks)
            )
            for branch, rank, k, score in picks:
                changes, hits, silenced = effect(data, eligible, k)
                table.append(
                    row(
                        arm,
                        branch,
                        rank,
                        k // 2,
                        f"{score:+.4f}",
                        len(changes),
                        *interval(changes),
                        2 * len(eligible),
                        hits,
                        silenced,
                    )
                )
        if f.marker(f.SPAN, arm).exists():
            data = f.checked(f.SPAN, arm, panel)
            primary = f.g.teacher(panel)
            shared, rows, error = span_results(panel[0], primary, data)
            refs = {"original": primary}
            if repeated is not None:
                refs["reserved"] = second
            for label, ref in refs.items():
                control = control_quality(panel[0], ref, data)
                if control:
                    quality.append(row(arm, label, *control))
                comparisons.extend(
                    row(arm, label, *values)
                    for values in span_comparisons(panel[0], ref, data)
                )
            notes.append(
                f"{arm} had {shared} pairs solved by both models"
                + (
                    f" and a mean absolute control mismatch of {error:.4f} logit units."
                    if rows
                    else " and no eligible comparisons."
                )
            )
            spans.extend(row(arm, *x) for x in rows)
    lines.extend(
        [
            "Forks count pairs that diverge before either closes its work. Prior is the median number of matching work tokens. Replay requires both native choices to recur when recomputing that position. Eligible also requires exchanging all attention outputs to reproduce both opposite choices. All FF counts eligible pairs that reverse under exchange of all feed-forward activations alone.",
            "",
            "| File | Split | Pairs | Forks | Prior | Replay | Eligible | All FF |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *cover,
            "",
            "Each selected layer and discovery estimate comes from Common alone. The effect is the increase in the other token’s logit advantage after a single exchange. Estimates weight groups equally. Intervals resample the check groups. Swapped counts individual next choices that move to the other token. Silenced counts any change after independently zeroing that branch at this position. Neither intervention modifies stored weights.",
            "",
            "| File | Branch | Selection | Layer | Discovery | Check groups | Check | 95% interval | Choices | Swapped | Silenced |",
            "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
            *table,
            "",
            "This retrospective breakdown uses the original student answers on eligible check pairs. Solved requires both answers. Missed includes every other pair. The second subset requires the teacher to solve both questions under both deadlines. Swapped counts individual next choices that switched to the opposite token. The two outcome groups may differ in other ways.",
            "",
            "| File | Subset | Original pair | Branch | Layer | Pairs | Choices | Swapped | Mean shift |",
            "|---|---|---|---|---:|---:|---:|---:|---:|",
            *outcomes,
            "",
            SPAN_TITLE,
            "",
            "Using only pairs solved both ways by the teacher and the student, substitute part of the other calculation from the first divergence. Each eligible pair tests two directions. First and control insert one token. Sixteen uses up to 16. Half uses half the remaining length available in both calculations, rounded up. Median counts forced tokens. Intact and reversed require both directions. This diagnostic does not count toward autonomous retention.",
            "",
        ]
    )
    if not notes:
        return lines + ["The continuation results are pending.", ""]
    lines.extend([" ".join(notes), ""])
    if spans:
        lines.extend(
            [
                "| File | Change | Pairs | Median | Original | Opposite | Other | Intact | Reversed |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *spans,
                "",
                "The following comparisons count switches to the opposite name on identical directions. A positive difference means A induced more switches than B. The teacher deadline determines which originally solved pairs qualify. Intervals for differences in percentage points resample the represented problem groups 2,000 times. Small samples and tied outcomes can give narrow intervals.",
                "",
                "| File | Teacher | A | B | Groups | Directions | A total | B total | A only | B only | Difference | 95% interval |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
                *comparisons,
                "",
                "How close was the third token to the copied one? Gap is the mean logit deficit relative to the original choice. Mismatch is the median absolute difference in gaps. The next two columns count trials within each tolerance. Half min and max give the range of copied lengths for the half condition.",
                "",
                "| File | Teacher | Directions | Copied gap | Control gap | Mismatch | Within 0.25 | Within 0.50 | Half min | Half max |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                *quality,
                "",
            ]
        )
    return lines
