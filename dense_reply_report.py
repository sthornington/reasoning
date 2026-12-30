"""Keep format diagnostics separate from strict first-attempt scores."""

import dense_reply_audit as a
from followups import row
from skills_probe import digest

v = a.v
h = v.h


def comparison(items, replay, teacher):
    if not len(items) == len(replay) == len(teacher):
        raise ValueError("Different tasks")
    correct = {
        i
        for i, (q, (_, ans, _, _)) in enumerate(zip(items, replay, strict=True))
        if ans == ("YES" if q.yes else "NO")
    }
    ref = {
        i
        for i, (q, (ans, _, done, closed)) in enumerate(
            zip(items, teacher, strict=True)
        )
        if done and closed and ans == ("YES" if q.yes else "NO")
    }
    lines = []
    for domain in ("all", *h.t.c.DOMAINS):
        ix = [i for i, q in enumerate(items) if domain in ("all", q.domain)]
        valid = sum(bool(replay[i][1]) for i in ix)
        ok = correct.intersection(ix)
        lines.append(
            (
                domain,
                len(ix),
                valid,
                len(ok),
                valid - len(ok),
                len(ix) - valid,
                len(ref.intersection(ix) - ok),
                sum(set(range(i, i + 4)) <= ok for i in ix[::4]),
            )
        )
    return lines


def report():
    if not a.marker(v.SMALL).exists():
        return []
    cfg = h.config()
    questions = h.c.cases()
    categories = []
    decisions = []
    for k in a.ORDER:
        if not a.marker(k).exists():
            break
        data = a.checked(k)
        for j, key in enumerate(h.c.NEW):
            rows = data["rows"][j * 128 : (j + 1) * 128]
            teacher = h.checked(cfg, key)
            items = questions[key]
            if digest([q.prompt for q in items]) != teacher["prompts"]:
                raise ValueError("Unpaired reference")
            categories.append(
                row(
                    k,
                    key,
                    *(
                        sum(r[0] == category for r in rows)
                        for category in (*a.CLEAN, *a.INVALID)
                    ),
                )
            )
            decisions.extend(
                row(k, key, *entry)
                for entry in comparison(items, rows, teacher["rows"])
            )
    return [
        "### What did the compact model put in the final answer field?",
        "",
        "This [format audit](ACTIVATIONS.md#is-the-free-answer-missing-or-in-another-format) followed the first strict failures. Replay matched all strict choices, token counts and completion flags. A finished reply with no closing token has no designated final answer. We discard work without inspecting its wording. Counts are exclusive, with timeouts assigned first.",
        "",
        "Strict allows bare uppercase YES or NO. Response and Answer allow the corresponding prefix and a colon. Plain allows a change in case or punctuation. Decorated accepts a bold or boxed choice. Both and Prose contain two or one choice words in longer replies and receive no credit.",
        "",
        "| File | Wording | Strict | Response | Answer | Plain | Decorated | Timeout | No close | Empty | Both | Prose | Other |",
        "|---|---|" + "---:|" * 11,
        *categories,
        "",
        "Diagnostic counts accept only the first five forms above. The original scores stand. Missing includes every response without an accepted answer. Missed counts the teacher's strict successes absent under diagnostic scoring.",
        "",
        "| File | Wording | Family | N | Accepted | Correct | Wrong | Missing | Missed | All four |",
        "|---|---|---|" + "---:|" * 7,
        *decisions,
        "",
    ]
