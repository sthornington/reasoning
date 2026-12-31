"""Read only verified first-token summaries. Keep norms, token ids and scores private."""

import dense_common_gain as g
from followups import row

START = "**Can a protected gain change recover the right tool choice?**"


def report():
    rows = []
    edits = []
    tests = []
    for a in g.FILES:
        if not g.marker(a).exists():
            continue
        data = g.checked(a)
        tests.append(g.passes(data["scores"]))
        for m in (g.BASE, "native", *g.ARMS):
            rows.append(row(a, m, *data["scores"][m]))
            if m in g.ARMS:
                norm, peak, train, test, error = data["effects"][m]
                edits.append(
                    row(
                        a,
                        m,
                        f"{norm:.4f}",
                        f"{peak:.4f}",
                        f"{train:+.5f}",
                        f"{test:+.5f}",
                        f"{error:.3g}",
                    )
                )
    if not rows:
        return []
    outcome = (
        "Passed all three files."
        if len(tests) == 3 and all(tests)
        else "Failed the transfer criterion."
        if not all(tests)
        else "Transfer pending."
    )
    return [
        START
        + " [One final normalization edit](ACTIVATIONS.md#can-one-edit-of-the-last-normalization-transfer-across-three-compressed-files). The three directions have the same length. Only drift supplied fitting states. The same relative changes apply to 2,560 unrotated coordinates in each file. Each exported copy has the original size and passes a byte comparison outside its final gain vector.",
        "",
        "Fit and Check show the change in average preference for the catalog on missing versus visible cards. The margin subtracts the mean score of the three other actions. Max protected shift is the largest absolute movement on the specified fitting constraints for that file, after rounding the weights.",
        "",
        "| File | Edit | Norm | Peak fraction | Fit | Check | Max protected shift |",
        "|---|---|---:|---:|---:|---:|---:|",
        *edits,
        "",
        "First-token predictions from the reloaded gain on 256 fixed histories. Unchanged uses the same full vocabulary calculation in double precision. Native gives the original runtime winners for comparison. Reasoning and Tool changes count disagreements with Unchanged. Both requires correct actions with the card present and missing. Each group contains eight decisions.",
        "",
        "| File | Edit | Reasoning changes /192 | Tool changes /64 | Right /64 | Lost | Gained | Groups /8 | Both /16 |",
        "|---|---|" + "---:|" * 7,
        *rows,
        "",
        outcome
        + " The contrasts change the number of visible cards. These are predictions on fixed histories. They measure neither independent search nor full reasoning answers.",
        "",
    ]
