"""Retain correct reading and stale-record recovery on the very same question."""

from followups import row


def paired(panel, rows, scores):
    seen, extra = {}, set()
    for q, trial in zip(panel, rows, strict=True):
        if q["uid"] != trial["uid"]:
            raise ValueError("Unmatched tool reply")
        tag = q["condition"]
        if tag not in ("reading", "mismatch"):
            continue
        k = q["name"], q["above"]
        pair = seen.setdefault(k, {})
        if tag in pair or ((q["observation"] == q["month"]) != (tag == "reading")):
            raise ValueError("Duplicate or inconsistent observation")
        pair[tag] = (q["q"], q["month"], q["others"])
        if tag == "reading" and trial["actions"][0][0] == "web":
            extra.add(k)
    if not seen or any(
        len(r) != 2 or r["mismatch"] != r["reading"] for r in seen.values()
    ):
        raise ValueError("The question or cards changed")

    def extract(field, kind):
        return {(name, above) for name, tag, above in scores[field] if tag == kind}

    requested = extract("first", "mismatch")
    stale = extract("minimal", "mismatch")
    current = extract("reading", "reading")
    if (
        not stale <= requested
        or not (requested | current) <= seen.keys()
        or extra & current
    ):
        raise ValueError("Invalid search or reading identity")
    wins = stale & current
    both = {name for name, above in wins if above and (name, False) in wins}
    return [len(x) for x in (requested, stale, extra, current, wins, both)], wins


def compare(mode, limit, panel, ref, deployments):
    import record_transfer as t
    import rule_baseline

    if (
        len({(q["name"], q["above"]) for q in panel if q["condition"] == "reading"})
        != 24
    ):
        raise ValueError("Missing independent question")
    entries = {"120B teacher": ref}
    if mode == "direct" and rule_baseline.DONE.exists():
        doc, scores = rule_baseline.checked()
        entries["Unedited 14B"] = (scores, doc["tools"])
    for k in (t.PARENT, *t.m.RECORD, *t.m.RETURN):
        if k in deployments:
            results, data = deployments[k]
            entries[t.m.ALL[k]] = (results["second"], data["second"]["rows"])
    results = {
        name: paired(panel, rows, scores) for name, (scores, rows) in entries.items()
    }
    target = results["120B teacher"][1]
    base = results.get(t.m.ALL[t.PARENT])
    table = []
    for name, (counts, wins) in results.items():
        change = (
            (len(wins - base[1]), len(base[1] - wins))
            if base and name in (*t.m.RECORD.values(), *t.m.RETURN.values())
            else ("–", "–")
        )
        table.append(
            row(limit, name, *counts, len(wins & target), len(target - wins), *change)
        )
    return table


def report(table):
    if not table:
        return []
    return [
        "### Can the same student refresh a stale record and accept the current one?",
        "",
        "On the independent catalog each of 24 questions has two versions with the same exhibit and cards. Call counts the right initial WEB request on the stale version. Stale also requires a correct grounded answer without extra calls. Unneeded counts WEB openings on the current version. Current requires a correct answer without searching. Both requires Stale and Current on the very same question. Both ways requires this for both comparison directions on a single exhibit. Kept and Missed count the teacher’s Both successes under the same budget. Added and Lost compare all Both successes to Common gain.",
        "",
        "| Tokens | File | Call | Stale | Unneeded | Current | Both /24 | Both ways /12 | Kept | Missed | Added | Lost |",
        "|---:|---|" + "---:|" * 10,
        *table,
        "",
    ]
