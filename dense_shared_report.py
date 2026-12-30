"""Compare training-only subspaces, interventions on new prompts and saved edits."""

from statistics import mean

import dense_contrast_report as earlier
import dense_shared as s
from followups import row

d, t = s.d, earlier.t.transfer


def group_values(values, indices):
    return [step[i] for step in values for i in indices]


def energy(data):
    rows = []
    for name, ids in s.GROUPS:
        values = [
            mean(group_values(data[field][part], ids))
            for part in (slice(None, d.STEPS), slice(d.STEPS, None))
            for field in ("energy", "control", s.TOKEN)
        ]
        rows.append(row(name, *(f"{x:.2%}" for x in values)))
    return [
        "### Do the same four directions recur in new decisions?",
        "",
        f"We [fixed one four-dimensional space](ACTIVATIONS.md#do-four-shared-directions-carry-decisions-to-new-prompts) using only the {data['kept']} passing training contrasts at layer 20. Each row shows the average fraction of squared gradient length within the indicated space, including pairs that failed the earlier swap. A large fraction means that a small move along these directions can change the score. It does not measure solution accuracy.",
        "",
        "Shared uses the leading four uncentered singular directions. Random uses a seeded orthogonal space. Token uses only the final output rows of the four first-action tokens and the normalization weights. We added Token after inspecting the other two fractions.",
        "",
        "| Task | Fit shared | Fit random | Fit token | Check shared | Check random | Check token |",
        "|---|" + "---:|" * 6,
        *rows,
        "",
    ]


def swap_stats(data, ids):
    base, swap, noise, token = (
        group_values(data[k], ids) for k in ("base", s.SHARED, "orthogonal", s.TOKEN)
    )
    moves = [
        (a[0], b[0], c[0], z[0])
        for a, b, c, z in zip(base, swap, noise, token, strict=True)
    ]
    return (
        len(moves),
        sum(d.passes(a, b, c) for a, b, c, _ in moves),
        mean(a - b for a, b, c, z in moves),
        mean(abs(a - c) for a, b, c, z in moves),
        mean(a - z for a, b, c, z in moves),
    )


def swaps(data):
    rows = []
    for name, ids in s.GROUPS:
        n, hits, *effects = swap_stats(data, ids)
        rows.append(row(name, n, hits, *(f"{x:.3f}" for x in effects)))
    return [
        "### Can a fixed swap move decisions across prompts?",
        "",
        "The same projection exchanges the last-position coordinates for each held pair in the wider student. Passed requires an initially positive contrast, a drop above 0.25 logits and a drop larger than the absolute orthogonal effect. Shared and Token give mean signed drops. Random gives the mean absolute effect of moving the shared coordinates in the orthogonal directions instead. The Token exchange uses its own coordinates and can have a different length.",
        "",
        "| Task | Pairs | Passed | Shared | Random | Token |",
        "|---|" + "---:|" * 5,
        *rows,
        "",
    ]


def measure(actual, prior, target, ids):
    cur, old, ref = (group_values(z, ids) for z in (actual, prior, target))

    def correct(values):
        return {i for i, v in enumerate(x for _, a, b in values for x in (a, b)) if v}

    hits, before, gold = map(correct, (cur, old, ref))
    error = mean(abs(x[0] - y[0]) for x, y in zip(cur, ref, strict=True))
    return (
        len(hits),
        len(hits - before),
        len(before - hits),
        len(gold),
        len(gold - hits),
        len(hits - gold),
        error,
    )


def transfers(data):
    rows = []
    for k in s.f.LAYOUTS:
        scores = data[k]
        for role in ("base", s.SHARED, "orthogonal", "full"):
            for name, ids in (("tools", range(6)), ("logic", [6]), ("riddle", [7])):
                *counts, err = measure(
                    scores[role], scores["base"], data["wide"]["base"], ids
                )
                rows.append(row(k, role, name, *counts, f"{err:.3f}"))
    return [
        "### What does transferring the shared coordinates repair?",
        "",
        "For each prefix the compact student takes the wider student’s four coordinates at layer 20. Orthogonal moves the same distance in unrelated directions. Full transfers the entire residual at that last position. The zero edit and unmodified replay must restore the original margins and first-token scores. Each transfer needs the wider model.",
        "",
        "Correct counts the expected next token on 72 tool, 12 logic and 12 riddle prefixes. The working before the first unequal token is supplied. Gained and Lost compare with the compact baseline. Wider counts correct tokens in the wider student. Missed and Extra compare with Wider. Error is the mean absolute discrepancy in paired logit contrasts from Wider.",
        "",
        "| Cut | Transfer | Task | Correct | Gained | Lost | Wider | Missed | Extra | Error |",
        "|---|---|---|" + "---:|" * 7,
        *rows,
        "",
    ]


def report(teachers):
    if not s.DONE.exists():
        return []
    data = s.records()
    lines = [
        *energy(data["geometry"]),
        *swaps(data["scores"]["wide"]),
        *transfers(data["scores"]),
    ]
    lines.extend(
        [
            "### How much does the single-layer edit add?",
            "",
            f"Each compact export has {s.f.p.PARAMS + s.f.COUNT + s.EXTRA:,} parameters in {s.f.p.SIZE + data['bytes']:,} bytes. Four extra columns at layer 20 add {s.EXTRA:,} parameters in {s.EXTRA * 2:,} bytes. We checked that rescaling preserved the original four columns and that all saved factors reloaded exactly.",
            "",
            "The input rows predict the difference between the wider and compact responses from the 512 training prefix occurrences. Shared writes the four gradient directions. Drift writes the four largest directions of the missing response. Negative subtracts the shared correction. Token writes the space of the four output rows. These files operate independently.",
            "",
        ]
    )
    for mode in d.u.MODES:
        if any(earlier.available(mode, t)):
            lines.extend(earlier.deployment(mode, teachers, t))
    return lines
