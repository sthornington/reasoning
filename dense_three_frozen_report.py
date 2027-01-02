"""Paired retention under a physical width change with identical decision weights."""

import dense_three_frozen_trial as m
import dense_three_negation_report as prior
from dense_channel_report import table
from followups import row

TITLE = "**Can a fixed decision module survive a smaller backbone?**"
ANCHOR = "can-a-fixed-decision-module-survive-a-smaller-backbone"
SIZES = m.SOURCE, m.SMALL
REF = {m.OLD: prior.teacher, m.NEW: m.fresh.reference}


def milestones():
    for p in m.PANELS:
        yield REF[p].SHORT
        yield REF[p].LONG
        for c in SIZES:
            stage = m.available(p, c).stage(c)
            for a in m.ORDER:
                yield stage.marker(p, a)


def counts(hits):
    _, pairs, groups, orders = prior.units(hits)
    return (len(hits), len(pairs), len(groups), len(orders))


def wording(hits):
    prior.units(hits)
    literal = {i for i in hits if not i & 8}
    idiom = {i ^ 8 for i in hits if i & 8}
    perfect = sum(
        all(i + k in hits for k in range(32)) for i in range(0, m.fresh.N, 32)
    )
    return (
        len(literal),
        len(idiom),
        len(literal & idiom),
        len(literal - idiom),
        len(idiom - literal),
        perfect,
    )


def effect(qs, base, now):
    return (
        len(base & now),
        len(now - base),
        len(base - now),
        *prior.earlier.interval(qs, set(range(len(qs))), base, now),
    )


def paired_hits(hits, mask):
    if mask not in (0, 1, 6, 8, 16):
        raise ValueError("Unknown counterfactual")
    return {i for i in hits if i <= (i ^ mask) and (i ^ mask) in hits}


def diagnostics(qs, price, earlier, later):
    """Partition lost successes by whether the opening decision still passed."""
    choices = [("Answers", 0), ("Measurement", 1), ("Negation", 6), ("Order", 16)]
    if price:
        choices.append(("Paraphrase", 8))
    if any(not exact <= signs for signs, exact in (earlier, later)):
        raise ValueError("Complete reply without correct opening")
    for label, mask in choices:
        space = paired_hits(set(range(len(qs))), mask)
        old_sign, old, sign, new = (paired_hits(s, mask) for s in (*earlier, *later))
        lost, gained = old - new, new - old
        yield (
            label,
            len(space),
            len(old),
            len(new),
            len(lost - sign),
            len(lost & sign),
            len(gained - old_sign),
            len(gained & old_sign),
            *prior.earlier.interval(qs, space, old, new),
        )


def overlap(before, after, teacher):
    first, second = before & teacher, after & teacher
    return (
        len(teacher),
        len(first),
        len(second),
        len(first - second),
        len(second - first),
        len(teacher - second),
    )


def completed(p):
    stages = [m.available(p, c).stage(c) for c in SIZES]
    arms = [a for a in m.ORDER if all(z.marker(p, a).is_file() for z in stages)]
    if arms and arms[0] != m.BASE:
        raise ValueError("Missing paired reference")
    if m.RESET in arms and tuple(arms) != m.ORDER:
        raise ValueError("Incomplete rollback series")
    return arms


def records(p, c, arms):
    body = m.export.checked()["files"][c]
    study = m.available(p, c)
    z = study.stage(c)
    heads = m.checked(c)
    if m.RESET in arms:
        if p == m.OLD and c == m.SOURCE:
            m.old.verify(c)
        else:
            study.verify(c)
    baseline = z.checked(p, m.BASE)
    for a in arms:
        cfg = z.config(p, a)
        raw, signals, seconds, rss = z.checked(p, a)
        if (
            signals != baseline[1]
            or cfg["original"]["model"] != body
            or cfg["head"] != heads[a]
            or len(raw) != m.fresh.N
        ):
            raise ValueError("Mismatched run")
        cost = (
            body["parameters"],
            body["bytes"] + m.head(c, a).stat().st_size,
            f"{seconds:.2f}",
            f"{rss:.1f}",
        )
        yield a, cfg, [(text, ids[-1] == 2) for ids, text in raw], cost


def match(x, y):
    if (
        x["inputs"] != y["inputs"]
        or x["head"] != y["head"]
        or x["panel"] != y["panel"]
        or x["arm"] != y["arm"]
        or x["original"]["model"] == y["original"]["model"]
    ):
        raise ValueError("Unmatched transfer")


def report():
    changes, performance, costs, phrases, retention, within = [], [], [], [], [], []
    notes, pairs = [], []
    for p, name in ((m.OLD, "Original"), (m.NEW, "Price")):
        arms = completed(p)
        if not arms:
            continue
        qs = m.PANELS[p].exam()
        status = (
            "rollback verified" if m.RESET in arms else "preliminary, rollback pending"
        )
        notes.append(f"{name} results are {status}.")
        refs = {}
        for long, mode, path in (
            (False, "Direct", REF[p].SHORT),
            (True, "Deliberating", REF[p].LONG),
        ):
            if not path.exists():
                continue
            raw, _ = REF[p].checked(long)
            exact = prior.earlier.study.score.hits(
                qs, [(t, d) for _, t, _, d, _ in raw]
            )[1]
            refs[mode] = exact
            performance.append(row(name, "120B", mode, *counts(exact)))
            if p == m.NEW:
                phrases.append(row("120B", mode, *wording(exact)))
        reference = {}
        for large, small in zip(*(records(p, c, arms) for c in SIZES), strict=True):
            a = large[0]
            match(large[1], small[1])
            if a == m.RESET:
                continue
            correct, decisions = [], []
            for c, (_, cfg, raw, cost) in zip(SIZES, (large, small), strict=True):
                signs, exact = prior.earlier.study.score.hits(qs, raw)
                decisions.append((signs, exact))
                correct.append(exact)
                performance.append(row(name, c, a, *counts(exact)))
                costs.append(row(name, c, a, *cost))
                if p == m.NEW:
                    phrases.append(row(c, a, *wording(exact)))
                if a == m.BASE:
                    reference[c] = exact
                else:
                    within.append(row(name, c, a, *effect(qs, reference[c], exact)))
            changes.append(row(name, a, *effect(qs, *correct)))
            pairs.extend(
                row(name, a, *counts_)
                for counts_ in diagnostics(qs, p == m.NEW, *decisions)
            )
            for mode, target in refs.items():
                for key, i in (("Answers", 0), ("Groups", 2)):
                    sets = [prior.units(s)[i] for s in (*correct, target)]
                    retention.append(row(name, a, mode, key, *overlap(*sets)))
    if not changes:
        return []
    out = [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "The decision module trained on plain80 is frozen. The only change between sizes is the backbone and its adapter. The original panel repeats earlier questions. Price uses new names, two new topics and matched paraphrases. "
        + " ".join(notes),
        "",
        "Exact requires both supporting values, a correct decision and a clean stop. Each of 384 pairs changes only negation. All eight crosses direction, negation and measurement. Both orders requires all sixteen answers for a subject and wording family.",
        "",
        *table(
            "Panel/Body/Module/Exact of 768/Pairs/All eight of 96/Both orders of 48",
            performance,
            3,
        ),
        "Compression changes from plain80 to plain106. Kept counts answers right at both sizes. Lost counts previous successes missed on the smaller body. Net intervals use the middle 95% of 1,000 paired subject resamples within topic.",
        "",
        *table("Panel/Module/Kept/Gained/Lost/Net/Low/High", changes, 2),
        "Exploratory breakdown by what changes between questions. Except for Answers, each unit needs both complete replies. A lost decision has at least one wrong or absent opening verdict on the smaller body. Other losses retain every opening but fail on the supporting details or termination. Gains use the same classification on the larger body. Net intervals resample subjects separately for each row.",
        "",
        *table(
            "Panel/Module/Unit/Total/Right 80/Right 106/Lost decision/Other lost/Gained decision/Other gained/Net/Low/High",
            pairs,
            3,
        ),
    ]
    if within:
        out.extend(
            [
                "Changing the decision weights within a fixed size, relative to the single labels projection. Arbitrary is a matched two-projection control.",
                "",
                *table("Panel/Body/Module/Kept/Gained/Lost/Net/Low/High", within, 3),
            ]
        )
    if phrases:
        out.extend(
            [
                "The 384 price comparisons appear once with higher or lower and once with north or south. Both requires the two complete answers. Perfect requires all 32 variations for a subject.",
                "",
                *table(
                    "Body/Module/Literal/Idiom/Both/Literal only/Idiom only/Perfect of 24",
                    phrases,
                    2,
                ),
            ]
        )
    if retention:
        out.extend(
            [
                "Teacher successes kept by each size under identical evidence. Direct and student outputs have 24 tokens. Deliberation allows 768. Lost and gained compare the smaller student with the larger student on teacher successes only. Missing counts every teacher success the smaller student misses.",
                "",
                *table(
                    "Panel/Module/Teacher/Unit/Solved/Kept 80/Kept 106/Lost/Gained/Missing",
                    retention,
                    4,
                ),
            ]
        )
    return out + [
        "Parameter counts cover the body with its adapter. File bytes also include the external decision module. Native generation time includes 32 repeat checks. Peak process memory excludes separate device allocations.",
        "",
        *table(
            "Panel/Body/Module/Body parameters/File bytes/Run seconds/Peak RSS MiB",
            costs,
            3,
        ),
    ]
