"""Teacher and source retention for independent sessions and unaided reasoning."""

from collections import Counter

import dense_three_exchange_source as ref
import dense_three_negation_report as earlier
from dense_channel_report import table
from followups import row
from width_study import read

t = ref.t
audit = earlier.audit
words = audit.prior.paired.words
TITLE = "**What did a smaller backbone keep on independent tasks?**"
ANCHOR = "what-did-a-smaller-backbone-keep-on-independent-tasks"
ARMS = (ref.SOURCE, *t.ORDER[:-1])


def milestones():
    yield words.trial.DEST
    for p in ref.PANELS:
        yield ref.marker(p)
        for arm in t.ORDER:
            yield t.marker(arm, p)


def available(p):
    if not ref.marker(p).exists():
        return []
    result = [ref.SOURCE] + [arm for arm in t.ORDER if t.marker(arm, p).exists()]
    if result[1:] != list(t.ORDER[: len(result) - 1]) or t.BASE not in result:
        raise ValueError("Incomplete source comparison")
    return result


def replies(p, arm):
    if arm == ref.SOURCE:
        return ref.checked(p)
    ref.verify(p, arm)
    return t.checked(arm, p)


def retention(source, current, target):
    both = target & source
    kept = current & target
    return (
        len(current),
        len(target),
        len(kept),
        len(target - current),
        len(both - current),
        len(kept - source),
        len(source - current),
        len(current - source),
    )


ERRORS = ("exact", "key", "format", "tool", "early", "invalid", "cutoff")


def action_error(expected, parsed, text):
    kind, key = parsed
    if kind == "cutoff":
        return "cutoff"
    if kind == "answer":
        return "early"
    if kind in ("facts", "web"):
        if kind != expected[0]:
            return "tool"
        return "exact" if key == expected[1] else "key"
    if kind != "invalid":
        raise ValueError("Unknown tool return")
    verb = text.strip().split()[:1]
    if verb in (["FACT"], ["WEB"]):
        return (
            "format"
            if verb == [{"facts": "FACT", "web": "WEB"}[expected[0]]]
            else "tool"
        )
    return "invalid"


def argument_error(text, expected):
    args = text.split()[1:]
    if not args:
        return "missing"
    if len(args) == 1 and expected.startswith(args[0]) and args[0] != expected:
        return "prefix"
    if "".join(args).startswith(expected) and "".join(args) != expected:
        return "extra"
    return "other"


def breakdown(z, doc, events):
    attempts, malformed = {}, {}
    for (tag, bench), letter in zip(z.s.PANELS, ("A", "B"), strict=True):
        qs = bench.panel()
        rows = doc[tag]["rows"]
        for step in range(2):
            active = [i for i, v in enumerate(rows) if len(v["actions"]) > step]
            if not active:
                continue
            raw = z.collect(z.batches(t.FROZEN, tag, step), len(active))[1]
            for i, (ids, text) in zip(active, raw, strict=True):
                q = qs[i]
                required = [
                    (kind, bench.e.keys(q)[kind]) for kind in bench.e.NEEDS[q["need"]]
                ]
                actions = [tuple(v[:2]) for v in rows[i]["actions"]]
                if (
                    tuple(bench.e.parse(text, ids[-1] == 2, bench.book))
                    != actions[step]
                ):
                    raise ValueError("Mismatched recorded action")
                if step >= len(required) or required[:step] != actions[:step]:
                    continue
                item = ("Search " + letter, (q["name"], q["condition"], q["above"]))
                attempts[step, item] = action_error(required[step], actions[step], text)
                if step == 0 and attempts[step, item] == "format":
                    malformed[item] = argument_error(text, required[step][1])
    if (
        sum(step == 0 for step, _ in attempts) != 192
        or {
            item
            for (step, item), reason in attempts.items()
            if step == 0 and reason == "exact"
        }
        != events["first"]
    ):
        raise ValueError("Opening actions disagree with replay")
    return attempts, malformed


def arguments(arm, needs, source, malformed):
    for label, group in (("All", malformed.keys()), ("Source correct", source)):
        errors = Counter(
            fault
            for item, fault in malformed.items()
            if item in group and needs[item] in ("catalog", "both")
        )
        yield row(
            arm,
            label,
            sum(errors.values()),
            *(errors[k] for k in ("prefix", "extra", "missing", "other")),
        )


def failures(arm, needs, source, current):
    for name, test in (
        (
            "Catalog first",
            lambda step, item: step == 0 and needs[item] in ("both", "catalog"),
        ),
        ("Web first", lambda step, item: step == 0 and needs[item] == "web"),
        ("Web after catalog", lambda step, item: step == 1),
        (
            "Source first successes",
            lambda step, item: step == 0 and source[step, item] == "exact",
        ),
    ):
        counts = Counter(v for (step, item), v in current.items() if test(step, item))
        yield row(arm, name, sum(counts.values()), *(counts[k] for k in ERRORS))


def sessions(z, doc, hits):
    cat = read(z.s.g.h.x.h.SNAPSHOT)
    sets = {
        kind: set()
        for kind in ("first", "sufficient", "correct", "minimal", "reading", "unneeded")
    }
    needs = {}
    for (tag, bench), letter in zip(z.s.PANELS, ("A", "B"), strict=True):
        for q, record in zip(bench.panel(), doc[tag]["rows"], strict=True):
            reading = q["need"] == "read"
            key = (
                ("Read " if reading else "Search ") + letter,
                (q["name"], q["condition"], q["above"]),
            )
            if q["uid"] != record["uid"] or key in needs:
                raise ValueError("Unpaired tool history")
            needs[key] = q["need"]
            result = bench.e.score(q, record["actions"], cat, 24, bench.book)
            if reading:
                if result["minimal"]:
                    sets["reading"].add(key)
                if result["lookups"]:
                    sets["unneeded"].add(key)
            else:
                for name in ("first", "sufficient", "correct", "minimal"):
                    if result[name]:
                        sets[name].add(key)
    if (
        sets["reading"] != hits["reading"]
        or sets["minimal"] != hits["search"]
        or not sets["minimal"] <= sets["correct"] <= sets["sufficient"]
        or not sets["minimal"] <= sets["first"]
        or len(needs) != 240
    ):
        raise ValueError("Session score mismatch")
    return sets, needs


def tools():
    from dense_report import teacher

    p = t.TOOL
    arms = available(p)
    if not arms:
        return []
    z = t.stage(t.BASE, p)
    refs = teacher()
    costs, changes, details, actions, keys = [], [], [], [], []
    before = None
    for arm in arms:
        hits, _, doc, sec, _ = replies(p, arm)
        if arm == t.RESET:
            continue
        events, needs = sessions(z, doc, hits)
        current, malformed = breakdown(
            ref.stage(p) if arm == ref.SOURCE else t.stage(arm, p), doc, events
        )
        if before is None:
            before = events
            original = needs
            source = current
        if needs != original:
            raise ValueError("Changed action requirements")
        actions.extend(failures(arm, needs, source, current))
        keys.extend(arguments(arm, needs, before["first"], malformed))
        costs.append(row(arm, *(len(v) for v in events.values()), f"{sec:.2f}"))
        for mode, target in zip(("Direct", "Deliberating"), refs, strict=True):
            for kind, metric in (("search", "minimal"), ("reading", "reading")):
                changes.append(
                    row(
                        arm,
                        mode,
                        kind,
                        *retention(before[metric], events[metric], target[kind]),
                    )
                )
        for condition in ("both", "catalog", "web", "read"):
            mask = {key for key, v in needs.items() if condition == v}
            reading = condition == "read"
            field = "reading" if reading else "minimal"
            name = "reading" if reading else "search"
            details.append(
                row(
                    arm,
                    condition,
                    len(mask),
                    len(mask & events["first"]) if not reading else "–",
                    *retention(
                        before[field] & mask, events[field] & mask, refs[1][name] & mask
                    ),
                )
            )
    return [
        "Independent sessions on a frozen source collection. Of 240 cases, 192 require a search and 48 supply all records. First counts correct first tool and key. Sufficient counts sessions that collected every required record. Grounded requires those records and a correct answer with supporting details. Minimal also requires the exact lookup sequence. Unneeded counts reading controls with a lookup. Seconds cover generation across both collections.",
        "",
        *table(
            "Body/First/Sufficient/Grounded/Minimal/Reading/Unneeded/Seconds", costs, 1
        ),
        "Each call is classified using the generated text and verified parser. Wrong key uses another valid key for the requested tool. Format includes an unregistered key or malformed arguments after the correct verb. Wrong tool includes malformed calls with the other verb. Early is a complete answer before obtaining the required evidence. Web after catalog includes only correct first catalog calls on two-step searches. Source first successes restricts the first call to sessions where plain80 requested the correct tool and key.",
        "",
        *table(
            "Body/Step/Attempts/Exact/Wrong key/Format/Wrong tool/Early/Invalid/Cutoff",
            actions,
            2,
        ),
        "Malformed opening catalog calls with the right verb. Prefix means the model ended its reply with one argument that was a nonempty, incomplete prefix of the required key. Extra means the argument text starts with the whole key and continues, ignoring whitespace. Source correct restricts these counts to calls the 515 MB student got right. No command is repaired for scoring.",
        "",
        *table(
            "Body/Subset/Malformed/Prefix/Extra/Missing/Other",
            keys,
            2,
        ),
        "Teacher comparisons use 24 tokens per action in direct mode and 768 in deliberating mode. The students have 24. For searches we require minimal success. Reading requires a correct answer without extra calls.",
        "",
        *table(
            "Body/Teacher/Task/Right/Teacher right/Kept/Missed/Lost shared/Gained teacher/All lost/All gained",
            changes,
            3,
        ),
        "Breakdown by the required action sequence, compared to the deliberating teacher. Both requires a catalog query followed by a measurement lookup.",
        "",
        *table(
            "Body/Requirement/Count/First/Right/Teacher right/Kept/Missed/Lost shared/Gained teacher/All lost/All gained",
            details,
            2,
        ),
    ]


def reasoning(p, arms):
    qs = words.data.questions()[words.data.section(p)]
    references = {k: v[p] for k, v in words.teachers().items()}
    groups = {}
    for arm in arms:
        raw, trace, _, _ = replies(p, arm)
        if arm != t.RESET:
            groups[arm] = audit.prior.earlier.assess(qs, raw, trace)
    return references, groups


def logic():
    results, rows, by_kind = {}, [], []
    for p in words.data.PANELS:
        arms = available(p)
        if arms:
            results[p] = reasoning(p, arms)
    if set(results) == set(words.data.PANELS):
        a, b = results.values()
        results["Both wordings"] = tuple(
            {k: words.joint(x[k], y[k]) for k in x if k in y}
            for x, y in zip(a, b, strict=True)
        )
    for p, (refs, scores) in results.items():
        source = scores[ref.SOURCE]
        for arm, hits in scores.items():
            for mode, target in refs.items():
                for key in ("answer", "flip", "stable", "both", "all"):
                    rows.append(
                        row(
                            p,
                            arm,
                            mode,
                            key,
                            *retention(source[key], hits[key], target[key]),
                        )
                    )
            for kind in words.data.prior.panel.FAMILIES:

                def pick(x, family=kind):
                    return {i for i in x["answer"] if i[0] == family}

                by_kind.append(
                    row(
                        p,
                        arm,
                        kind,
                        *retention(pick(source), pick(hits), pick(refs["direct"])),
                    )
                )
    if not rows:
        return []
    return [
        "Each wording contains 1,536 unaided decisions on the same 32 worlds. Flip pairs change the relevant input. Stable pairs change an irrelevant input. Both requires both kinds of pairs in both question directions. All additionally requires all three answer codes. Each row is scored against the specified 120B mode.",
        "",
        *table(
            "Panel/Body/Mode/Unit/Right/Teacher right/Kept/Missed/Lost shared/Gained teacher/All lost/All gained",
            rows,
            4,
        ),
        "Each family has 384 individual answers per wording, scored against the direct teacher.",
        "",
        *table(
            "Panel/Body/Family/Right/Teacher right/Kept/Missed/Lost shared/Gained teacher/All lost/All gained",
            by_kind,
            3,
        ),
    ]


def replica():
    p = t.LOGIC[-1]
    arms = available(p)
    if not arms:
        return []
    data = t.m.old.sessions.logic.fresh
    qs = data.questions()
    teacher = [
        [q.uid, txt.strip() if done else "", n, done, data.panel.t.DIRECT]
        for q, (_, txt, n, done) in zip(
            qs, data.reference().checked()["rows"], strict=True
        )
    ]

    def score(items):
        return audit.prior.transfer.prev.score.score(qs, items, data.panel.FAMILIES)[1]

    expected = score(teacher)
    rows = []
    for arm in arms:
        records = replies(p, arm)[0]
        if arm == t.RESET:
            continue
        now = score(audit.prior.transfer.prev.direct.score.bridge.decode(qs, records))
        if arm == ref.SOURCE:
            before = now
        for unit in expected:
            rows.append(
                row(arm, unit, *retention(before[unit], now[unit], expected[unit]))
            )
    return [
        "Independent 1,152-answer replication scored against the direct teacher.",
        "",
        *table(
            "Body/Unit/Right/Teacher right/Kept/Missed/Lost shared/Gained teacher/All lost/All gained",
            rows,
            2,
        ),
    ]


def report():
    names = [p for p in ref.PANELS if available(p)]
    if not names:
        return []
    notes = [
        p + (" rollback verified." if t.RESET in available(p) else " rollback pending.")
        for p in names
    ]
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Plain80 is the 515 MB reference. Base is the 491 MB body. The other bodies change feed-forward groups at the same smaller size. The single decision projection and all other decision weights are identical. Kept and Missed count teacher successes. Lost shared counts successes of both the teacher and plain80 that this body missed. Gained teacher counts teacher successes that plain80 missed and this body recovered. All lost and All gained use plain80 alone as the reference.",
        "",
        " ".join(notes),
        "",
        *tools(),
        *logic(),
        *replica(),
    ]
