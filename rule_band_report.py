"""Summarize matched activation changes, deployed interventions and independent outcomes."""

from itertools import combinations
from statistics import correlation, mean

import rule_band_fit as fit
from followups import row
from width_study import read

b = fit.b


def openings(ids, values, labels):
    if len(values) != len(labels) or not labels or len(labels) % 4:
        raise ValueError("Missing quartet")
    successes = [v[0] == ids[k] for v, k in zip(values, labels, strict=True)]
    count = len(labels) // 4
    return (
        count,
        *(sum(successes[i::4]) for i in range(4)),
        sum(all(successes[i : i + 4]) for i in range(0, len(labels), 4)),
    )


def indices():
    return {
        "Fit": list(range(96)),
        "Other exhibits": list(range(96, 288)),
        "Same wording": [i for i in range(96, 288) if i % 16 < 8],
        "Other wording": [i for i in range(96, 288) if i % 16 >= 8],
    }


def selected(scan):
    effects = scan["choices"]["effects"]
    rows = []
    for name, mask in {**scan["choices"]["masks"], b.DONOR: b.FULL}.items():
        choices = [i for i in range(b.GROUPS) if mask & (1 << i)]
        rows.append(
            row(
                name,
                len(choices),
                (mask & scan["choices"]["masks"]["centered12"]).bit_count(),
                *(
                    f"{sum(effects[i][field] for i in choices):+.4f}"
                    for field in (0, 1)
                ),
            )
        )
    return [
        "### Can the down projection distinguish missing from supplied evidence?",
        "",
        "The [packed group test](ACTIVATIONS.md#can-smaller-changes-within-block-12-respond-to-missing-evidence) starts with cross010, where only block 16 uses the sequential fit. It transfers parts of the sequential fit at block 12. Each of 33 switches changes the contribution of 256 active channels to every output coordinate, at every token, by replacing existing Q3_K bytes. The scan measured 96 prompts per switch. Restoring the source matrix reproduced the full first-token logits on every prompt.",
        "",
        "We used the 120B teacher’s verified sequences of database request, web request and verdict to assign the appropriate first token when the supplied evidence changes. Fits use six exhibits, two directions of comparison and two wordings. Within each matched quartet the four states require a database request alone, a database request followed by web, a web request alone or a verdict. The question and the underlying decision stay fixed.",
        "",
        "Centered score subtracts the mean logit change for that token across the quartet before averaging the changes for the required tokens. A constant preference for any token cancels. Loss reduction is the decrease in average first-token negative log likelihood in nats. The predicted changes below add the single-group effects. Shared counts overlap with the centered selection. Reverse takes the lowest centered scores. Random uses a fixed seed. The last row predicts the result of switching the entire matrix.",
        "",
        "| File | Groups | Shared | Predicted centered score | Predicted loss reduction |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
        *stability(scan),
    ]


def halves():
    # 6 exhibits by 2 comparison directions by 2 wordings by 4 evidence conditions.
    groupings = {
        "Exhibits": [{0, *part} for part in combinations(range(1, 6), 2)],
        "Directions": [{0}],
        "Wordings": [{0}],
    }
    for name, parts in groupings.items():
        groups = {"Exhibits": 16, "Directions": 8, "Wordings": 4}
        for part in parts:
            first = {
                i
                for i in range(96)
                if (i // groups[name]) % (6 if name == "Exhibits" else 2) in part
            }
            yield name, sorted(first), sorted(set(range(96)) - first)


def stability(scan):
    vals = scan["data"]["values"]
    labels = [r[2] for r in b.training()[0]]

    def rank(indices):
        y = [labels[j] for j in indices]
        before = [vals["0"][j] for j in indices]
        effects = [
            b.scores(before, [vals[str(mask)][j] for j in indices], y)
            for mask in b.SINGLES
        ]
        return effects, b.choose(effects)

    groups = {}
    for name, one, two in halves():
        a, left = rank(one)
        z, right = rank(two)
        for index, method in enumerate(("centered12", "loss12")):
            overlap = (left[method] & right[method]).bit_count()
            corr = correlation([u[index] for u in a], [u[index] for u in z])
            groups.setdefault((name, method), []).append((overlap, corr))
    rows = []
    for (name, method), values in groups.items():
        shared, coefficients = zip(*values, strict=True)
        rows.append(
            row(
                name,
                method,
                len(values),
                min(shared),
                f"{mean(shared):.2f}",
                max(shared),
                f"{mean(coefficients):.3f}",
            )
        )
    return [
        "### Did independent halves of the lessons select the same groups?",
        "",
        "This exploratory check repeats selection on disjoint halves of the 96 fitting prompts, keeping the four evidence states together. It covers all ten unordered splits of six exhibits into two groups of three. Direction and wording each give one split. Shared counts the intersection of the selected elevens. Uniform independent selections would share 3.67 groups on average. Correlation is the mean Pearson correlation between the two sets of 33 scores. Splits reuse the same data and give descriptive comparisons only. These checks have no effect on the exported files.",
        "",
        "| Split | Score | Splits | Min shared | Mean shared | Max shared | Correlation |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not b.SCAN.exists():
        return []
    scan = b.checked()
    lines = selected(scan)
    if not fit.DONE.exists():
        return lines
    doc = read(fit.DONE)
    files = fit.verify(scan, doc)
    outcomes = doc["replay"]
    labels = [r[2] for part in b.training() for r in part]
    ids = scan["data"]["ids"]
    base = outcomes[b.BASE]
    openings_rows, score_rows = [], []
    for group, subset in indices().items():
        y = [labels[i] for i in subset]
        reference = [base[i] for i in subset]
        for name in fit.identities(doc["config"]):
            obs = [outcomes[name][i] for i in subset]
            openings_rows.append(row(group, name, *openings(ids, obs, y)))
            if group in ("Fit", "Other exhibits"):
                c, l = b.scores(reference, obs, y)
                score_rows.append(row(group, name, f"{c:+.4f}", f"{l:+.4f}"))
    lines.extend(
        [
            "### Did the selected groups work together after export?",
            "",
            f"Each edited file has {files['centered12']['parameters']:,} stored parameters in {files['centered12']['bytes']:,} bytes. The full substitution reproduced cross110 byte for byte. On all 288 prompts per file, an independent load reproduced the in-memory top token, four action logits and log normalizer. The ranking was frozen before checking the other six exhibits. Positive changes favor the intended token relative to cross010.",
            "",
            "| Panel | File | Measured centered score | Measured loss reduction |",
            "|---|---|---:|---:|",
            *score_rows,
            "",
            "The four state counts report a correct first token. All four requires the four correct choices on the same question and wording. The final two panels partition Other exhibits by whether the phrasing appeared in training. Repeated wordings share the same evidence. Complete requests, searches and readings are scored separately on the evaluation catalogs.",
            "",
            "| Panel | File | Quartets | Database | Both | Web | Verdict | All four |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *openings_rows,
            "",
        ]
    )
    lines.extend(account(scan, outcomes))
    return lines


def contributions(source, individual, joint, label):
    """Exact difference between summed single improvements and the joint result."""
    import math

    def four(z):
        high = max(z[2:])
        return z[label + 2] - high - math.log(sum(math.exp(a - high) for a in z[2:]))

    def full(z):
        return z[label + 2] - z[1]

    # Index 0 contains the winning token and index 1 the full log normalizer.
    # Only the four action logits are meaningful in the synthetic vector.
    summed = [None, None] + [
        x + sum(z[i] - x for z in individual) for i, x in enumerate(source[2:], 2)
    ]

    def departure(fn):
        return fn(joint) - fn(source) - sum(fn(v) - fn(source) for v in individual)

    def mass(v):
        return full(v) - four(v)

    predicted = sum(full(v) - full(source) for v in individual)
    observed = full(joint) - full(source)
    interaction = four(joint) - four(summed)
    curvature = (
        four(summed) - four(source) - sum(four(v) - four(source) for v in individual)
    )
    outside = departure(mass)
    if not math.isclose(
        observed, predicted + interaction + curvature + outside, abs_tol=1e-9
    ):
        raise ValueError("Incomplete accounting of log probabilities")
    return predicted, curvature, interaction, outside, observed


def account(scan, results):
    values = scan["data"]["values"]
    labels = [x[2] for x in b.training()[0]]
    rows = []
    for name, mask in fit.identities(fit.config(scan)).items():
        if not mask:
            continue
        effects = []
        for i, label in enumerate(labels):
            switched = [values[str(bit)][i] for bit in b.SINGLES if bit & mask]
            effects.append(
                contributions(values["0"][i], switched, results[name][i], label)
            )
        rows.append(row(name, *(f"{mean(v):+.4f}" for v in zip(*effects, strict=True))))
    return [
        "### Why can the sum of the effects have the wrong sign?",
        "",
        "The 96 fitting prompts allow an exact accounting of the prediction error. Each entry is a change in log probability of the teacher’s first token, averaged in nats. Positive numbers favor that token. The prediction plus the three corrections equals the observed change before rounding.",
        "",
        "| File | Sum of separate effects | Score curvature | Logit interaction | Outside mass | Measured |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "First restrict the competition to the four possible action tokens. Score curvature is the change from adding the individual logit differences before scoring them instead of adding the scores. Logit interaction is the further change from substituting the measured joint logits for those predicted by addition. Outside mass accounts for the remaining change in the total probability of the four tokens among the full vocabulary. Each term measures a departure from the single-group prediction. The split depends on the chosen four tokens and order of calculation.",
        "",
    ]


def comparisons(files):
    import rule_family_stats
    import rule_joint_report as r

    t, y = r.trial, r.year
    arms = (b.BASE, *b.ARMS)
    rows = []
    for panel in ("direct", "year"):
        if panel == "direct":
            if not all(k in files and t.marker(k, panel).exists() for k in arms):
                continue
            labels = ("All searches", "All readings")
            teacher = r.categories(panel, t.b.teacher(panel))
            observed = {
                k: r.categories(panel, t.checked(k, panel, files)[0]) for k in arms
            }
        else:
            if not all(k in files and y.marker(k).exists() for k in arms):
                continue
            labels = ("Both Search", "Both Read")
            teacher = y.other.categories(
                y.other.season.checked("teacher")[0]["teacher"]
            )
            observed = {k: y.other.categories(y.checked(k, files)) for k in arms}
        for i, label in enumerate(labels):
            groups = r.families(panel, reading=bool(i))
            reference = teacher[label][1]
            now = observed["centered12"][label][1]
            for k in arms:
                if k == "centered12":
                    continue
                original = observed[k][label][1]
                gains, losses, up, down, same, p = rule_family_stats.grouped(
                    groups, original, now
                )
                rows.append(
                    row(
                        panel,
                        label,
                        k,
                        len(original),
                        len(now),
                        gains,
                        losses,
                        len((now - original) & reference),
                        len((original - now) & reference),
                        up,
                        down,
                        same,
                        f"{p:.4f}",
                    )
                )
    if not rows:
        return []
    return [
        "### Which decisions did the centered groups recover or lose?",
        "",
        "The centered selection is compared with each file on identical cases. Teacher gains and losses count only cases the 120B teacher solved. Better, worse and tied count topics by net change. The two-sided p-value compares total successes after exchanging the model labels within entire topics. These exploratory checks share observations and have no adjustment for multiple comparisons. Year requires both wordings of the same question.",
        "",
        "| Panel | Task | From | Before | Centered | Gains | Losses | Teacher gains | Teacher losses | Better | Worse | Tied | p-value |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
