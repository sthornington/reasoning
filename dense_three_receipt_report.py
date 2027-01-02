"""Compare conditional address interventions and ordinary full-session generation."""

import dense_three_exchange_scores as metrics
import dense_three_receipt_trial as z
from dense_channel_report import table
from followups import row
from width_study import read

h, fit = z.h, z.fit
TITLE = "**Does the student's own command divert its date lookup?**"
ANCHOR = "does-the-students-own-command-divert-its-date-lookup"


def milestones():
    yield h.READY
    yield fit.READY
    yield metrics.words.trial.DEST
    for p in z.PANELS:
        for a in z.ORDER:
            yield z.marker(p, a)


def available(p):
    arms = [a for a in z.ORDER if z.marker(p, a).is_file()]
    if arms != list(z.ORDER[: len(arms)]):
        raise ValueError("Incomplete treatment sequence")
    return arms


def diagnostic():
    parsed = h.checked()
    rows = []
    for a in h.ORDER[:-1]:
        raw, events, *_ = parsed[a]
        for use in ("both", "catalog"):
            n = valid = right = web = exact = answer = off = 0
            for (_, x, _, _, _, need, month), (ids, txt), ev in zip(
                h.cases(), raw, events, strict=True
            ):
                if use != need:
                    continue
                j = ev[10]
                n += 1
                valid += j in h.dates(x)
                right += x[j : j + 7] == h.key_ids(month)
                web += ids[0] == 1488
                exact += ids[-1] == 2 and txt.split() == ["WEB", month]
                answer += ids[0] in (57445, 14089)
                off += ev[-1] < h.s.GATE
            rows.append(row(a, use, n, valid, right, web, exact, answer, off))
    return [
        "Replay of the 491 MB Align student's own 119 correct first catalog requests. Both needs a second lookup. Catalog already has the needed observation. Valid counts pointers to any date and Right pointers to the requested date. Web and Answer classify the opening token only. Exact checks the complete web command and stop. Off counts inactive command detectors. The original replies and pointer traces repeated on restoration.",
        "",
        *table("Intervention/Need/Count/Valid/Right/Web/Exact/Answer/Off", rows, 2),
        "Web forces just the source. Command excludes two positions after the prior FACT verb from the date locator's similarity calculation. Verb excludes two positions covering the verb itself. Dates restricts the same location scores to date-shaped candidates. First and Last replace the location with the earliest or latest date. These controls use the existing prompt. Last benefits from the returned card's fixed position. No replay earns task credit.",
        "",
    ]


def calibration():
    held = fit.checked()["held"]
    size = h.HEAD.stat().st_size + h.s.w.fit.cap.runner().deployment(h.C)[1]["bytes"]
    return [
        f"Each deployment is {size:,} bytes. Only the 64 date coefficients change. Paired fits 216 synthetic records and their 216 command variants. Plain and Receipt each use one side. Foil points to a different card in the same training pairs. The original map reproduces the runtime's selected position across all 648 captures.",
        "",
        "On 12 held-out synthetic name families, Plain right and Receipt right each cover 108 prompts. Joint requires both correct. First, Middle and Last count correct command variants by record position out of 36 each. These are internal positions.",
        "",
        *table(
            "Map/Plain right/Receipt right/Joint/First/Middle/Last",
            [row(a, *held[a]) for a in z.ORDER[:-1]],
            1,
        ),
    ]


def terminal(stage, doc):
    cat = read(stage.s.g.h.x.h.SNAPSHOT)
    total = ordered = formatted = decision = card = value = complete = 0
    for tag, b in stage.s.PANELS:
        for q, r in zip(b.panel(), doc[tag]["rows"], strict=True):
            if q["need"] != "both":
                continue
            actions = r["actions"]
            required = [(kind, b.e.keys(q)[kind]) for kind in b.e.NEEDS["both"]]
            total += 1
            if [tuple(a[:2]) for a in actions[:2]] != required:
                continue
            ordered += 1
            if len(actions) != 3:
                raise ValueError("Missing last round")
            if actions[-1][0] != "answer":
                continue
            formatted += 1
            sign, key, number = actions[-1][1].split()
            good = (
                sign == b.e.target(q, cat),
                key == q["card"],
                float(number) == cat[q["month"]]["magnitude"],
            )
            decision += good[0]
            card += good[1]
            value += good[2]
            complete += all(good)
    if total != 96:
        raise ValueError("Changed two-call tasks")
    return ordered, formatted, decision, card, value, complete


def reversals(stage, needs, events):
    from collections import Counter

    cat = read(stage.s.g.h.x.h.SNAPSHOT)
    targets = {}
    for (tag, b), label in zip(stage.s.PANELS, ("Search A", "Search B"), strict=True):
        for q in b.panel():
            if q["need"] == "both":
                item = label, (q["name"], q["condition"], q["above"])
                targets[item] = b.e.target(q, cat)
    if set(targets) != {k for k, v in needs.items() if v == "both"}:
        raise ValueError("Mismatched two-tool tasks")
    result = []
    for label in ("Search A", "Search B"):
        keys = {k for k in targets if k[0] == label}
        pairs = {k[1][:2] for k in keys}
        if (
            len(keys) != 48
            or len(pairs) != 24
            or any(len({targets[k] for k in keys if k[1][:2] == p}) != 2 for p in pairs)
        ):
            raise ValueError("Paired decisions did not reverse")

        def score(kind, keys=keys):
            correct = keys & events[kind]
            counts = Counter(k[1][:2] for k in correct)
            return len(correct), sum(n == 2 for n in counts.values())

        result.append(
            (
                label,
                *score("sufficient"),
                *score("minimal"),
                len({k[1][0] for k in keys & events["minimal"]}),
            )
        )
    return result


def searches():
    from dense_report import teacher

    arms = available(z.TOOLS)
    if not arms:
        return []
    refs = teacher()
    stage = z.stage.stage(z.TOOLS)
    summary, transfer, end, detail, pairs = [], [], [], [], []
    for a in arms:
        hits, _, doc, sec, _ = z.checked(z.TOOLS, a)
        if a == fit.RESET:
            continue
        ev, needs = metrics.sessions(stage, doc, hits)
        if a == fit.BASE:
            baseline, types = ev, needs
        if needs != types:
            raise ValueError("Changed controls")
        summary.append(
            row(
                a,
                *(
                    len(ev[k])
                    for k in (
                        "first",
                        "sufficient",
                        "correct",
                        "minimal",
                        "reading",
                        "unneeded",
                    )
                ),
                f"{sec:.2f}",
            )
        )
        for use in ("catalog", "web", "both"):
            mask = {k for k, t in needs.items() if t == use}
            detail.append(
                row(
                    a,
                    use,
                    len(mask),
                    *(len(ev[k] & mask) for k in ("first", "sufficient", "minimal")),
                    len((baseline["minimal"] - ev["minimal"]) & mask),
                    len((ev["minimal"] - baseline["minimal"]) & mask),
                )
            )
        finals = terminal(stage, doc)
        if finals[-1] != len(ev["minimal"] & mask):
            raise ValueError("Two-call outcome mismatch")
        end.append(row(a, *finals))
        pairs.extend(row(a, *x) for x in reversals(stage, needs, ev))
        for mode, ref in zip(("direct", "deliberating"), refs, strict=True):
            for k, name in (("minimal", "search"), ("reading", "reading")):
                transfer.append(
                    row(
                        a, mode, name, *metrics.retention(baseline[k], ev[k], ref[name])
                    )
                )
    return [
        "Autonomous requests and answers on 192 searches plus 48 supplied-record controls. Sufficient means both required records or the one missing record were retrieved. Grounded needs a correct decision, card and value. Minimal also requires exactly the necessary requests in order. Unneeded counts reading controls with a lookup. Seconds cover generation on all 240 histories including repeats.",
        "",
        *table(
            "Map/First/Sufficient/Grounded/Minimal/Reading/Unneeded/Seconds", summary, 1
        ),
        *table("Map/Need/Count/First/Sufficient/Minimal/Lost/Gained", detail, 2),
        "On the 96 two-tool tasks, Ordered counts both exact calls in order. Formatted requires a parseable answer afterward. Decision, Card and Value count each correct field among formatted replies. All requires all three.",
        "",
        *table("Map/Ordered/Formatted/Decision/Card/Value/All", end, 1),
        "Each two-tool panel has 12 subjects and 24 pairs with opposite correct decisions. Sufficient and Minimal count individual tasks. Paired retrieval requires all necessary records on both sides. Paired success requires both grounded decisions with minimal calls. Subjects counts distinct subjects with at least one success.",
        "",
        *table(
            "Map/Panel/Sufficient/Paired retrieval/Minimal/Paired success/Subjects",
            pairs,
            2,
        ),
        "Overlap with the 120B teacher's successes at 24 tokens per action for Direct and 768 for Deliberating. Students have 24. Shared lost and Teacher gains are changes within teacher successes. Lost and Gained compare all successes to Before.",
        "",
        *table(
            "Map/Teacher/Task/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
            transfer,
            3,
        ),
    ]


def reasoning():
    arms = available(z.LOGIC)
    if not arms:
        return []
    w = metrics.words
    qs = w.data.questions()[w.data.section(z.LOGIC)]
    refs = w.teachers()
    rows = []
    for a in arms:
        raw, trace, sec, rss = z.checked(z.LOGIC, a)
        if a == fit.RESET:
            continue
        now = metrics.audit.prior.earlier.assess(qs, raw, trace)
        if a == fit.BASE:
            base, old = now, raw
        same = sum(x == y for x, y in zip(old, raw, strict=True))
        for mode, ref in refs.items():
            for k in ("answer", "flip", "stable", "both", "all"):
                rows.append(
                    row(
                        a,
                        mode,
                        k,
                        same,
                        *metrics.retention(base[k], now[k], ref[z.LOGIC][k]),
                        f"{sec:.2f}",
                        f"{rss:.1f}",
                    )
                )
    return [
        "Unaided control on the first wording of 1,536 reasoning decisions. Identical counts unchanged token histories. Timing and peak process memory include repeats.",
        "",
        *table(
            "Map/Teacher/Unit/Identical/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained/Seconds/RSS MiB",
            rows,
            3,
        ),
    ]


def report():
    if not h.READY.is_file():
        return []
    state = " ".join(
        p
        + (" rollback verified." if fit.RESET in available(p) else " rollback pending.")
        for p in z.PANELS
    )
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        *diagnostic(),
        *(calibration() if fit.READY.is_file() else []),
        state,
        "",
        *searches(),
        *reasoning(),
    ]
