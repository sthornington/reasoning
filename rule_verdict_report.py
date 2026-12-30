"""Publish aggregate outcomes of the CPU readout intervention."""

import rule_verdict_fit as fit
from followups import row


def report():
    if not fit.RESULT.exists():
        return []
    doc = fit.v.read(fit.RESULT)
    trial = fit.checked(doc)
    info = doc["physical"]["fit"]
    rows = []
    tools = []
    for split in fit.v.SPLITS:
        parent = trial["parent"][split]
        for arm in ("parent", "center", "reverse", "ideal"):
            t = trial[arm][split]
            for kind in fit.v.CONTEXTS[:2]:
                results = t[kind]
                old = set(parent[kind]["right"])
                new = set(results["right"])
                rows.append(
                    row(
                        split,
                        arm,
                        kind,
                        *(
                            len(results[x])
                            for x in (
                                "ordered",
                                "right",
                                "yes",
                                "no",
                                "reversed",
                                "other",
                            )
                        ),
                        len(new - old),
                        len(old - new),
                    )
                )
            if arm != "ideal":
                stats = []
                for kind in fit.v.CONTEXTS[2:]:
                    old = set(parent[kind]["correct"])
                    new = set(t[kind]["correct"])
                    stats.extend([len(new), len(new - old), len(old - new)])
                tools.append(row(split, arm, *stats))
    return [
        "### Can editing the last normalization weights recover a lost distinction?",
        "",
        "The [paired readout experiment](ACTIVATIONS.md#does-the-model-distinguish-opposite-questions-behind-a-repeated-verdict) uses the exported Low student. Reading supplies both records directly. Both supplies a completed two-call history. Each condition contains the same six pairs of opposite questions. Select fits the change. Check uses different topics. Reworded repeats the Check topics with new wording. These are first-token diagnostics, with no autonomous tool use.",
        "",
        "Ordered counts pairs where the YES minus NO score is higher on the YES question. Right requires both correct first tokens against the entire vocabulary. YES and NO count repeated decisions. Reversed counts pairs where both decisions were backwards. Other means at least one winner was a different token. Gains and losses compare fully correct pairs with the parent.",
        "",
        "| Panel | Change | History | Ordered /6 | Right | YES | NO | Reversed | Other | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Center fits a common shift for each training pair without telling the fit which answer is correct. Reverse applies the opposite change. Ideal centers the scores separately using both questions at evaluation time. It illustrates the effect of removing a shared bias and cannot run on a single question.",
        "",
        "Tool controls count the correct first token on twelve prompts per condition. Missing needs the fact database first. Supplied needs the archive. The fit targets zero change in the YES minus NO score for these controls, which leaves the other vocabulary scores unconstrained.",
        "",
        "| Panel | Change | Fact /12 | Gained | Lost | Archive /12 | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *tools,
        "",
        f"The largest requested change was capped at {100 * info['max_change']:.2f}% by dividing the fitted vector by {info['divisor']:.2f}. Both exports use {doc['bytes']:,} bytes including the unchanged adapter. Only the 3,072 final normalization scales could change. Each file was compared byte by byte outside those scales.",
        "",
        f"The CPU replay recomputed all 131,072 token scores from each of 144 final vectors. It checked the YES and NO scores, best competing token and score, and overall winner against 144 full parent runs and six full runs for each export. The maximum absolute score discrepancy was {max(doc['peaks'].values()):.3g}. All six rollback vectors and recorded logits matched exactly. This check measures neither latency nor runtime memory.",
        "",
    ]
