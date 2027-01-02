"""Separate key location from the decision to stop."""

from statistics import fmean

import dense_three_key_stop as s
from dense_channel_report import table
from followups import row

TITLE = "**Does an early stop hide the right lookup key?**"
ANCHOR = "does-an-early-stop-hide-the-right-lookup-key"


def shortfall(a, b):
    return (
        a[-1] == b[-1] == 2
        and len(b) < len(a)
        and b[:-1] == a[: len(b) - 1]
        and len(b) in (4, 5)
        and b[0] == s.old.FACT_TOKEN
    )


def outcomes(ref, labels, parsed):
    catalog = {
        i: q for i, (_, kind, q, _) in enumerate(labels) if kind in ("catalog", "both")
    }
    if len(catalog) != 144 or len(ref) != s.N:
        raise ValueError("Changed opening split")

    def hits(out):
        return {
            i
            for i, k in catalog.items()
            if out[i][0][-1] == 2 and out[i][1].split() == ["FACT", k]
        }

    base = parsed[s.BASE][1]
    source, initial = hits(ref), hits(base)
    missing = {i for i in source - initial if shortfall(ref[i][0], base[i][0])}
    rows = {}
    for a, (_, replies, events, sec, rss) in parsed.items():
        if a == s.RESET:
            continue
        correct = hits(replies)
        changed = {
            i for i, (x, y) in enumerate(zip(base, replies, strict=True)) if x != y
        }
        touched = {i for i, e in enumerate(events) if any(x[9] for x in e)}
        if not changed <= touched:
            raise ValueError("Changed without intervention")
        rows[a] = (
            len(touched),
            len(changed - catalog.keys()),
            len(correct),
            len(initial - correct),
            len(correct - initial),
            len(missing & correct),
            len(source & correct),
            len(source - correct),
            f"{sec:.2f}",
            f"{rss:.1f}",
        )
    records = []
    for i in sorted(missing):
        last = parsed[s.BASE][2][i][-1]
        expected = ref[i][0][len(base[i][0]) - 1]
        if last[7] != len(base[i][0]) - 1 or last[1] != 2:
            raise ValueError("Changed prefix termination")
        records.append(
            (
                last[7],
                last[0] == 2,
                last[10] >= s.GATE,
                last[5] == 22,
                last[2] == expected,
                last[3] == expected,
                last[10],
                last[11 if last[7] == 3 else 12],
                last[13],
            )
        )
    return rows, records


def milestones():
    for c in s.CUTS:
        yield s.marker(c)


def report():
    if not any(s.marker(c).exists() for c in s.CUTS):
        return []
    prompts, labels, before = s.cases(s.BIG)
    ref = [item for _, item in before]
    rows, details = [], []
    for c in s.CUTS:
        if not s.marker(c).exists():
            continue
        inputs, conditions, _ = s.cases(c)
        if inputs != prompts or labels != conditions:
            raise ValueError("Unmatched openings")
        summary, events = outcomes(ref, labels, s.checked(c))
        for a, values in summary.items():
            rows.append(row(c, a, *values))
        for j in (3, 4):
            cases = [v for v in events if v[0] == j]
            if cases:
                details.append(
                    row(
                        c,
                        j - 2,
                        len(cases),
                        *(sum(e[k] for e in cases) for k in range(1, 6)),
                        *(f"{fmean(e[k] for e in cases):.4f}" for k in range(6, 9)),
                    )
                )
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Plain80 is the 515 MB student. Plain106 is the 491 MB student with five updated reasoning rows. Each generated the first reply on all 240 frozen histories. Scores count exact commands on the 144 that require the catalog. At a natural stop after the first or second key token, Second or Third temporarily activates the corresponding copy operation. Both permits both changes. The model selects the source position. Restoring ordinary generation reproduced tokens and traces. This intervention measures opening requests only.",
        "",
        "Touched counts replies with an intervention. Other changed counts changed replies outside catalog tasks. Lost and Gained compare the same file under natural generation. Recovered counts fixed incomplete token prefixes on commands plain80 got right. Kept and Missed refer to all correct catalog calls by plain80. Timings and peak host memory include repeat checks and tracing.",
        "",
        *table(
            "Body/Intervention/Touched/Other changed/Correct/Lost/Gained/Recovered/Kept/Missed/Seconds/RSS MiB",
            rows,
            2,
        ),
        *(
            [
                "The incomplete keys match a proper token prefix of a correct 515 MB command. Prior stop counts raw decoder predictions of the end token before the command mechanism. Enabled checks the detector against 0.7. Stop checks if the operation selector chose termination. Pointer and Copy count correct next tokens at the predicted position and after the usual copy boost. The last three columns are mean activation scores.",
                "",
                *table(
                    "Body/Key tokens/Incomplete/Prior stop/Enabled/Stop/Pointer/Copy/Detector/Continue/Terminate",
                    details,
                    1,
                ),
            ]
            if details
            else []
        ),
    ]
