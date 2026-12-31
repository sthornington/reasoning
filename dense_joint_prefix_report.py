"""Report counts of early changes and final decisions under capped donor help."""

import dense_joint_memory_report as mr
import dense_joint_prefix as p
from followups import row

START = "**How many early disagreements must the wider model correct?**"


def evaluate(targets, prior, doc):
    rows = doc["rows"]

    def positions(items, mode):
        exact = set()
        order = set()
        for i, ((s, _, answer, _), r) in enumerate(zip(targets, items, strict=True)):
            if s != "games":
                raise ValueError("Expected games")
            full, loose = mr.classify(answer, r[mode][:5], True)
            if full:
                exact.add(i)
            if loose:
                order.add(i)
        return exact, order

    before = positions(prior, "ddd")[0]
    after = positions(prior, "wdd")[0]
    gains = after - before
    results = {}
    for m in p.ARMS:
        solved, loose = positions(rows, m)
        values = [z[m] for z in rows]
        changes = [v[4] for v in values]
        first = sorted(v[6] for v in values if v[4])
        results[m] = [
            len(solved),
            len(loose),
            len(solved - before),
            len(before - solved),
            len(gains & solved),
            len(first),
            sum(changes),
            min(first, default="—"),
            max(first, default="—"),
            sum(v[1] for v in values),
        ]
    flags = []
    for name, ctrl in (("one", "other1"), ("four", "other4")):
        z = results[name]
        flags.append(
            bool(gains)
            and 2 * z[4] >= len(gains)
            and z[0] > results[ctrl][0]
            and not z[3]
        )
    if results["base"][:5] != results["reset"][:5] or results["base"][2:4] != [0, 0]:
        raise ValueError("Baseline moved")
    return results, len(gains), flags


def report():
    sizes, results = [], []
    for panel in p.PANELS:
        if not p.marker(panel).exists():
            continue
        targets, prev, doc = p.checked(panel)
        stats, n, ok = evaluate(targets, prev, doc)
        sizes.append(
            row(
                panel,
                doc["common"],
                n,
                *("yes" if val else "no" for val in ok),
                f"{doc['seconds']:.2f}",
            )
        )
        results.extend(row(panel, m, *values) for m, values in stats.items())
    if not sizes:
        return []
    return [
        START
        + " [Prefix experiment](ACTIVATIONS.md#can-a-few-early-decisions-replace-the-wider-models-complete-work). The small model resumes independent generation at the override limit or after at most 128 work positions. These are fixed game histories. A prefix can contain clues or even an inferred answer. Common counts initial tokens shared by all 24 wider paths on that panel. Whole gains count new exact answers with the wider work and smaller reader. To pass a limit must reproduce at least half of those gains, beat the unrelated donor in exact responses and lose no correct replies. Runtime includes all interventions and both original loads.",
        "",
        *mr.compact.table(
            "Panel/Common/Whole gains/One passed/Four passed/Seconds", sizes, 1
        ),
        "Other uses the next game with the same button names in panel order. Numbers refer to the allowed count of different token choices. First128 uses the whole available prefix up to 128 positions. Gain and loss compare with the unassisted smaller model. Recovered counts the whole-work gains kept by this intervention. Cases counts how many replies were directly steered. First and last are the minimum and maximum positions of the first changed choice, starting from zero. Output tokens include the choices supplied by the donor.",
        "",
        *mr.compact.table(
            "Panel/Arm/Exact/Spaces allowed/Gain/Lost/Recovered/Cases/Overrides/First/Last/Tokens",
            results,
            2,
        ),
    ]
