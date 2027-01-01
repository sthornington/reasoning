"""Publish grouped request scores and paired successes without any prompt text."""

import dense_three_action_report as prior
import dense_three_request_trial as trial
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row
from width_study import read

TITLE = "**Can the student select a date and stop at the end of a name?**"
ANCHOR = "can-the-student-select-a-date-and-stop-at-the-end-of-a-name"
data, fit = trial.data, trial.fit


def milestones():
    yield fit.READY
    yield data.REF
    for panel in trial.PANELS:
        yield trial.marker(panel, fit.RESET)


def training():
    doc = fit.checked()
    rows = []
    for arm in fit.ORDER[:-1]:
        norm, guard, common, *counts = doc["results"][arm]
        rows.append(row(arm, f"{norm:.2f}", f"{guard:.2g}", f"{common:.2g}", *counts))
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Development only. Date measures choosing among six positions after a supplied prefix. Three requires all three requested dates on a fixed roster. Name measures the next copying or stopping decision after a supplied name prefix. Norm measures the weight change. Guard gives the largest score change in the edited continuation rows on 5,160 old inputs. Sum checks drift in the sum of the three rows after saving.",
        "",
        *table(
            "File/Norm/Guard/Sum/Date of 432/Three of 144/Name of 864/Second of 288/Third of 144/Stop of 432",
            rows,
            1,
        ),
    ]


def groups(qs, kind):
    result = []
    for i in range(0, len(qs), 18):
        for j in range(3):
            start = i + (3 * j if kind == data.WEB else 9 + j)
            ids = tuple(start + v * (1 if kind == data.WEB else 3) for v in range(3))
            g = [qs[v] for v in ids]
            if (
                any(q["kind"] != kind for q in g)
                or (kind == data.WEB and [q["index"] for q in g] != [0, 1, 2])
                or (
                    kind == data.FACT
                    and (
                        len({q["subject"] for q in g}) != 1
                        or [q["width"] for q in g] != [1, 2, 3]
                    )
                )
            ):
                raise ValueError("Lost matched requests")
            result.append(ids)
    return result


def score(qs, answers):
    if len(answers) != len(qs):
        raise ValueError("Invalid request count")
    return {
        i
        for i, (q, s) in enumerate(zip(qs, answers, strict=True))
        if s.strip() == q["gold"]
    }


def held():
    qs = data.questions(data.checked()["names"], True)
    hits = {}
    teacher = "120B"
    if data.REF.exists():
        hits[teacher] = score(
            qs,
            [
                text if done else ""
                for _, text, _, done in data.teacher().checked()["rows"]
            ],
        )
    ready = trial.marker(trial.FRESH, fit.RESET).exists()
    times = {}
    openings = {}
    if ready:
        s = trial.fresh()
        s.checked(fit.RESET, panel=trial.FRESH)
        for arm in fit.ORDER[:-1]:
            replies = s.checked(arm, panel=trial.FRESH)[0]
            openings[arm] = [ids[0] for ids, _ in replies]
            hits[arm] = score(
                qs, [text if ids[-1] == 2 else "" for ids, text in replies]
            )
            doc = read(trial.marker(trial.FRESH, arm))
            times[arm] = doc["data"]["seconds"]
    if not hits:
        return []
    rows = []
    for kind in (data.WEB, data.FACT):
        g = groups(qs, kind)
        all_ids = {i for triple in g for i in triple}
        for arm, correct in hits.items():
            own = correct & all_ids
            retained = ["—"] * 3
            if arm != teacher and teacher in hits:
                right = hits[teacher] & all_ids
                old = hits[fit.BASE] & right
                retained = [len(own & right), len((own & right) - old), len(old - own)]
            rows.append(
                row(
                    arm,
                    kind,
                    len(own),
                    *(sum(qs[i]["width"] == w for i in own) for w in (1, 2, 3)),
                    sum(set(t) <= own for t in g),
                    *retained,
                )
            )
    out = [
        "Independent single requests on 12 unseen stems. Each reply must finish with exactly the right command after trimming outer whitespace. One, Two and Three split by name length. All requires the entire matched triple. Kept counts teacher successes. Gained and Lost compare those successes to Matched.",
        "",
        *table(
            "File/Request/Correct of 216/One of 72/Two of 72/Three of 72/All of 72/Kept/Gained/Lost",
            rows,
            2,
        ),
    ]
    if ready:
        changes = []
        for kind in (data.WEB, data.FACT):
            ids = {i for i, q in enumerate(qs) if q["kind"] == kind}
            expected = 1488 if kind == data.WEB else 19267
            old = hits[fit.BASE] & ids
            for arm, tokens in openings.items():
                own = hits[arm] & ids
                changes.append(
                    row(
                        arm,
                        kind,
                        sum(tokens[i] == expected for i in ids),
                        sum(tokens[i] != openings[fit.BASE][i] for i in ids),
                        len(own - old),
                        len(old - own),
                    )
                )
        out.extend(
            [
                "All 216 requests per type, irrespective of teacher performance. Source counts correct first tokens. Changed counts different first tokens from Matched. Gained and Lost compare complete requests to Matched.",
                "",
                *table("File/Request/Source/Changed/Gained/Lost", changes, 2),
                "Restoring Matched reproduced all 432 responses. Total student seconds per file include repeated checks. "
                + ", ".join(f"{arm} {sec:.1f}" for arm, sec in times.items())
                + ".",
                "",
            ]
        )
    return out


def report():
    if not fit.READY.exists():
        return []
    z = isolated(prior)
    z.trial, z.fit = trial, fit
    return [*training(), *held(), *z.deployment()]
