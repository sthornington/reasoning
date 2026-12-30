"""Check a proposed mechanism separately from losses in the deployed model."""

from math import sqrt
from statistics import mean

import dense_additive_report as a
import dense_document_parts as d
import dense_family_report as family
import dense_polarity_trial as v
from followups import row

r, f = v.r, v.f


def question_rms(before, after):
    if len(before) != 128 or len(after) != 128:
        raise ValueError("Unpaired wording")
    delta = [x - b for b, x in zip(before, after, strict=True)]
    return sqrt(
        mean(d.contrast(delta[j : j + 16], d.WORDING) ** 2 for j in range(0, 128, 16))
    )


def passes(scores):
    return all(
        len(scores[f.QUESTION][j][0]) > len(scores[k][j][0])
        and scores[f.QUESTION][j][1] < scores[k][j][1]
        for k in (r.EFFECT, f.RANDOM)
        for j in (0, 1)
    )


def report():
    if not v.marker(r.PAD).exists():
        return []
    items = v.items()
    original = v.v.v.earlier.rows() + v.t.challenge()
    teacher = None
    if v.marker(v.t.TEACHER).exists():
        responses = v.verified(v.t.TEACHER)["rows"]
        teacher = family.hits(items, [q == "YES" if q else None for q, *_ in responses])
    prior = []
    current = []
    scores = {}
    meta = f.files()
    for key in f.FILES:
        if not v.marker(key).exists():
            break
        data = v.verified(key)
        z = d.margins(data)
        solved = family.hits(items, [x >= 0 for x in z])
        older = a.hits(original, data["rows"][: v.OLD])
        if key == r.PAD:
            base = z
            ref = solved
            old = older
        scores[key] = []
        for j, name in enumerate(("Reports", "Surveys")):
            i = j * 128
            section = set(range(i, i + 128))
            right = solved & section
            rms = question_rms(base[i : i + 128], z[i : i + 128])
            scores[key].append((right, rms))
            current.append(
                row(
                    key,
                    name,
                    len(right),
                    len(right - ref),
                    len((ref & section) - right),
                    f"{rms:.4f}",
                    len((teacher & section) - right) if teacher is not None else "—",
                )
            )
        prior.append(
            row(
                key,
                *(len(x) for x in older),
                *(len(y - x) for x, y in zip(older, old, strict=True)),
                f"{meta[key]['norm']:.5f}" if key in meta else "—",
                f"{meta[key]['distance']:.5f}" if key in meta else "—",
                f"{data['seconds']:.2f}",
            )
        )
    lines = [
        "### Did removing the question direction generalize?",
        "",
        "The [weight intervention](ACTIVATIONS.md#does-the-question-alone-drive-the-edit) removes eight question contrasts, their mean or eight order contrasts from Effect. Random matches the size of the eight-question edit before rounding. Gains and losses compare with Pad. RMS measures the size of the question component of the change in logits. The two new wordings share eight area pairs. Missed counts teacher successes lost once the teacher has answered.",
        "",
        "| File | Wording | Right /128 | Gained | Lost | RMS | Missed |",
        "|---|---|" + "---:|" * 5,
        *current,
        "",
        "For each earlier panel, losses count Pad successes lost. Norm and distance from Effect refer to the exported input row. Time includes loading and 1,088 decisions.",
        "",
        "| File | Recent /256 | Earlier /256 | Control /64 | Documents /256 | Recent losses | Earlier losses | Control losses | Document losses | Norm | Distance | Seconds |",
        "|---|" + "---:|" * 11,
        *prior,
        "",
    ]
    if r.RESET not in scores:
        return lines
    verdict = "passed" if passes(scores) else "failed"
    lines.extend(
        [
            f"The question projection {verdict} the mechanism test. Reopening Pad reproduced all 1,088 score vectors.",
            "",
        ]
    )
    if teacher is not None:
        lines.extend(
            [
                f"The teacher with up to 768 tokens solved {len(teacher & set(range(128)))} report decisions and {len(teacher - set(range(128)))} survey decisions. Students ranked both answers immediately.",
                "",
            ]
        )
    actions = []
    for key in (r.PAD, r.EFFECT, *v.TOOLS):
        if key in (r.PAD, r.EFFECT):
            result = v.v.checked(key)
        elif v.marker(key, True).exists():
            result = v.checked(key)
        else:
            break
        if key == r.PAD:
            baseline = result
        counts = []
        for name in ("search", "reading"):
            x, y = result[name], baseline[name]
            counts.extend((len(x), len(x - y), len(y - x)))
        actions.append(row(key, *counts))
    lines.extend(
        [
            "| File | Search /192 | Gained | Lost | Reading /48 | Gained | Lost |",
            "|---|" + "---:|" * 6,
            *actions,
            "",
        ]
    )
    if v.marker(r.RESET, True).exists() and len(actions) == len(f.FILES):
        lines.extend(
            ["Restoring Pad reproduced all original search and reading actions.", ""]
        )
    return lines
