"""Compare guard projection and attenuation against the same unedited trajectories."""

import dense_switch_quiet_trial as q
import dense_switch_repeat_report as y
from dense_channel_report import table
from followups import row
from width_study import read

c, h, x, v = q.c, q.h, q.x, q.v
START = "**Can we silence the product outside the comparison?**"


def repeats(b):
    for m in q.FILES:
        path = b.marker(m)
        old = path.parent / "initial-config" / path.name
        if old.exists():
            prior = read(old)
            now = b.stage().checked(m)
            for key in ("rows", "tokens"):
                if now[key] != prior["data"][key]:
                    raise ValueError("Controller correction changed direct replies")


def departures():
    import dense_report
    import dense_route_audit as audit

    prior = x.q.replay()
    guard = q.panel(q.TOOLS)
    original = prior.stage().t.tool_checked(c.BASE)[0]["search"]
    cohort = original & dense_report.teacher()[1]["search"]
    rows = []
    for b, names in (
        (prior, ("padded", "muted", "positive", "negative")),
        (guard, q.FILES[:-1]),
    ):
        if not b.marker(c.RESET, q.TOOLS).exists():
            continue
        b.stage().t.tool_checked(c.RESET)
        for m in names:
            hits = b.stage().t.tool_checked(m)[0]
            reasons = audit.stages(b.marker(m, q.TOOLS), hits)
            counts = audit.counts(reasons, cohort)
            if sum(counts) != len(cohort) or counts[-1] != len(cohort & hits["search"]):
                raise ValueError("Unreconciled search failures")
            rows.append(row(m, *counts))
    return [
        "First deviations on the 88 searches that Eight and the 120B teacher both solved. Source through Format concern the first request. Later covers a wrong or missing subsequent request. Extra through Verdict concern replies after the required requests. Each row includes all 88 cases.",
        "",
        *table(
            "File/Source/Key/Answer/Format/Later/Extra/Invalid/Citation/Verdict/Success",
            rows,
            1,
        ),
    ]


def report():
    if not h.READY.exists():
        return []
    doc = h.checked(verify=True)
    effects = []
    for m in h.MODES:
        ref = doc["refs"][m]
        effects.append(
            row(
                m,
                ref["parameters"],
                ref["bytes"],
                *(f"{z:.5g}" for z in doc["effects"][m]),
            )
        )
    lines = [
        START
        + " [Protocol](ACTIVATIONS.md#can-the-two-products-be-silenced-on-unrelated-inputs). Length is the relative norm of the two factors. Change measures maximum deviation on 288 training inputs. Constraint measures maximum absolute projection on 160 separate guard inputs. Product error compares the FP16 implementation with the original desired product on frozen development states. Guard product gives the largest absolute value after FP16 storage. Full reproduced the original Positive adapter byte for byte.",
        "",
        *table(
            "File/Parameters/Bytes/Length/Change/Constraint/Product error/Guard product",
            effects,
            1,
        ),
    ]
    cases = []
    diffs = []
    cost = []
    for which in (q.FIRST, q.SECOND):
        b = q.panel(which)
        if not b.marker(c.RESET).exists():
            continue
        b.stage().checked(c.RESET)
        repeats(b)
        trial = x.q.replay().stage() if which == q.FIRST else x.student()
        qs = b.old.s.study()[x.s.TEST]
        scorer = y.w.metrics if which == q.FIRST else y.scorer()
        files = {
            c.BASE: trial.checked(c.BASE),
            "muted": trial.checked("muted"),
            "full": trial.checked("positive"),
        }
        files.update({m: b.stage().checked(m) for m in q.FILES[:-1]})
        old = files[c.BASE]["rows"]
        for m, item in files.items():
            answers = item["rows"]
            data = scorer(qs, answers)
            cost.append(
                row(
                    m,
                    which,
                    sum(z[2] for z in answers),
                    f"{sum(item['buffers'].values()):.2f}",
                    f"{item['seconds']:.2f}",
                )
            )
            for k in (*b.old.s.KINDS, "all"):
                counts = data[k][0]
                cases.append(row(m, which, k, counts[0], counts[1], *counts[3:]))
                right = [
                    (
                        u[3] and u[1].upper().strip() == t.answer,
                        w[3] and w[1].upper().strip() == t.answer,
                    )
                    for t, u, w in zip(qs, old, answers, strict=True)
                    if k == "all" or t.kind == k
                ]
                diffs.append(
                    row(
                        m,
                        which,
                        k,
                        sum(a and b for a, b in right),
                        sum(b and not a for a, b in right),
                        sum(a and not b for a, b in right),
                    )
                )
    if cases:
        lines += [
            "Unrestricted direct answers. Initial includes sums, order and switches. Repeat uses the new comparison draw. Letters requires both letter assignments, Both adds word responses, and Complete requires every reply in a group. Each panel restored the original replies.",
            "",
            *table(
                "File/Panel/Family/Asked/Valid/Right/Word/AB/BA/Letters/Both/Complete",
                cases,
                3,
            ),
            "Changes relative to Eight by individual reply.",
            "",
            *table("File/Panel/Family/Preserved/Gained/Lost", diffs, 3),
            "Generation costs without startup.",
            "",
            *table("File/Panel/Tokens/MiB/Seconds", cost, 2),
        ]
    tool = q.panel(q.TOOLS)
    if tool.marker(c.RESET, q.TOOLS).exists():
        import dense_report

        reader = tool.stage().t
        reader.tool_checked(c.RESET)
        prior = x.q.replay().stage().t
        gold = dense_report.teacher()[1]
        base = prior.tool_checked(c.BASE)[0]
        data = {
            "muted": prior.tool_checked("muted"),
            "full": prior.tool_checked("positive"),
        }
        data.update({m: reader.tool_checked(m) for m in q.FILES[:-1]})
        tools = []
        for m, (scores, record) in data.items():
            info = record["data"]
            for k in ("search", "reading"):
                tools.append(
                    row(
                        m,
                        k,
                        len(gold[k]),
                        len(scores[k]),
                        *y.w.earlier.retained(base[k], scores[k], gold[k]),
                        f"{sum(info['buffers'].values()):.2f}",
                        f"{sum(info[l]['seconds'] for l in ('first', 'second')):.2f}",
                    )
                )
        lines += [
            "Teacher retention relative to Eight with the same evidence access. Solved counts all successful cases. Timings cover both tests. Rollback reproduced all original trajectories.",
            "",
            *table(
                "File/Task/Teacher/Solved/Before/After/Both/Gained/Lost/Neither/MiB/Seconds",
                tools,
                2,
            ),
        ]
    return lines + departures()
