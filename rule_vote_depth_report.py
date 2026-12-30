"""Aggregate measured additions, reciprocal exchanges and exported attention edits."""

from statistics import fmean

import rule_vote_rank as rank
import rule_vote_report as votes
import rule_vote_swap as swap
from followups import row

d, f, gpu = swap.d, swap.f, swap.gpu


def label(site):
    if site in swap.SPANS:
        return "Layers " + swap.SPANS[site]
    return d.METHODS[site % 2].capitalize() + " " + str(site // 2)


def decompose(data, signals):
    rows = []
    for name, panel in (("Discovery", signals[:12]), ("Check", signals[12:])):
        sample = d.means(panel)
        for site in swap.sites(data["selection"]):
            if site in swap.SPANS:
                end = site - 52
                indices = range(end - 3, end + 1)
            else:
                indices = (site,)
            vals = [sum(sample[i][c] for i in indices) for c in range(3)]
            positive = sum(sum(x[i][2] for i in indices) > 0 for x in panel)
            rows.append(row(name, label(site), *(f"{z:+.3f}" for z in vals), positive))
        rows.append(
            row(
                name,
                "Total including runtime rounding",
                *(f"{sum(x):+.3f}" for x in zip(*sample, strict=True)),
                sum(sum(u[2] for u in x) > 0 for x in panel),
            )
        )
    return [
        "### Which layers favor the wrong answer at equality?",
        "",
        f"We captured the last position after attention and after the feed-forward step in all 26 layers. All 432 normalized vectors and scores exactly matched the original GPU run. We measured the contribution of each residual addition to the final YES minus NO score, using the original normalization denominator. The first attention step includes the embedding. The largest absolute difference between the summed contributions and the runtime score was {max(abs(x[-1]) for x in data['values']):.4f}.",
        "",
        "The earthquake and wave columns compare “below” with “less than” at equality. Positive values favor YES for “below”. To calculate excess, subtract the average difference at the neighboring measurements, then subtract the wave result from the earthquake result. Positive counts records with positive excess out of twelve. The discovery half determined the single sites. The last twelve were already in the original aggregate. The two-layer comparisons are exploratory and overlap the single sites. This table measures contributions to the score. An intervention can also change downstream computations.",
        "",
        "| Split | Addition | Earthquake | Wave | Excess | Positive |",
        "|---|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def exchanges(data, results, base):
    old = votes.cross_sets(base)
    rows = []
    for site in swap.sites(data["selection"]):
        changes = results["scores"][str(site)]
        full = [changes.get(str(i), u) for i, u in enumerate(base)]
        new = votes.cross_sets(full)
        for key, (before, _) in old.items():
            subject, word = key
            eq = (9 if subject == "Quake" else 0) + (4 if word == "Below" else 5)
            delta = [
                f.margin(full[i]) - f.margin(base[i]) for i in range(eq, len(base), 18)
            ]
            after = new[key][0]
            rows.append(
                row(
                    label(site),
                    subject,
                    word,
                    f"{fmean(delta[:12]):+.3f}",
                    f"{fmean(delta[12:]):+.3f}",
                    sum(
                        f.winner(full[i]) == swap.v.NO for i in range(eq, len(base), 18)
                    ),
                    len(before["six"]),
                    *votes.changed(after["six"], before["six"]),
                )
            )
    return [
        "### Can an activation swap repair the decision?",
        "",
        f"Exchange only the last-position addition with the one from the synonymous question, then run the remaining layers. Each recipient keeps its own prefix. In the two-layer tests we exchange the net addition at the end of both layers. All {results['replays']} original, identity and rollback probes reproduced the unmodified result exactly.",
        "",
        "First and last give the mean change in the YES minus NO score at equality in each half. A negative change favors the correct NO. Right at equality counts correct first tokens out of 24. The final four columns require all six first tokens for a record, including the three unchanged “at least” decisions. Below and Less than identify the recipient. Every swap uses a second prompt and does not itself change a weight.",
        "",
        "| Addition | Subject | Recipient | First | Last | Right at equality | Prior six | Now six | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def fitting():
    fit = rank.records()
    gate = fit["screen"]
    n = len(gate["indices"])
    lines = [
        "### Can a single rank reproduce the change?",
        "",
        f"On {n} of the first twelve earthquake records, the deliberating teacher answered both equivalent questions correctly and the student failed only on “below” at equality. The layer 23 attention swap reduced the student’s YES margin on {gate['lowered']} of those records.",
        "",
    ]
    if not gate["passed"]:
        return lines + [
            "The intervention failed the selection rule. No adapter was fitted.",
            "",
        ]
    rows = []
    for arm in rank.ARMS:
        x = fit["files"][arm]
        rows.append(
            row(
                arm,
                x["layer"],
                x["strength"],
                f"{x['norm']:.4g}",
                f"{x['target']:.3f}",
                f"{x['other_rms']:.3f}",
                f"{x['parameters']:,}",
                f"{x['bytes']:,}",
            )
        )
    return lines + [
        f"The average decrease was {gate['means'][0]:.3f} at layer 23 and {gate['means'][1]:.3f} at layer 7. The teacher selects examples. The direction comes from the student. The fit uses only the first twelve records and 24 control openings. The projection also sees the penultimate position with target zero. All four files preserve the original packed base and every existing adapter tensor.",
        "",
        "Norm is the Frobenius norm of the additional weight matrix. Fitted and Other show the mean prediction on the targets and root mean square on the zero controls before scaling the output. Parameters and bytes include both files. See the complete answer table above for generated responses. The second half is an internal check. Unseen decisions are needed to establish transfer.",
        "",
        "| Adapter | Layer | Scale | Norm | Fitted | Other | Parameters | Bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not d.DONE.is_file():
        return []
    data, signals = d.checked()
    lines = decompose(data, signals)
    if swap.DONE.is_file():
        lines += exchanges(data, swap.checked(), gpu.checked("parent")["cross"])
    if rank.DONE.is_file():
        lines += fitting()
    return lines
