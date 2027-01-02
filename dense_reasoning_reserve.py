"""Compare recorded decisions at a fixed cap, including a short fallback after timeout."""

import dense_reasoning_native as n
from dense_channel_report import table
from followups import row

b = n.b
q = b.q
RESERVE = b.ref.limit(b.DIRECT)
TOTAL = b.ref.limit(b.LONG)
DEADLINE = TOTAL - RESERVE
SKILLS = tuple(k for k in q.SKILLS if k not in q.INTERACTIVE)


def decide(short, long):
    text, size, done = long
    if (
        not 1 <= size <= TOTAL
        or not 1 <= short[1] <= RESERVE
        or (not done and size != TOTAL)
    ):
        raise ValueError("Invalid recorded budget")
    if size <= DEADLINE and done and text.strip():
        return long, False, size
    return short, True, min(size, DEADLINE) + short[1]


def opened(trial, mode):
    path = trial.marker(mode)
    if not path.is_file():
        path = path.with_suffix(".progress")
        if not path.is_file():
            return {}
        doc = trial.STORE.load(path, trial.config(mode))
        trial.validate(mode, doc, False)
        prompts = q.first(trial.panel.panel())
        entries = trial.replies(doc["opening"], prompts, trial.limit(mode), False)
    else:
        entries = trial.checked(mode)[1]
        prompts = q.first(trial.panel.panel())
    return dict(zip(prompts[: len(entries)], entries, strict=True))


def scores(questions, short, long, teacher):
    if any(case.move for case in questions):
        raise ValueError("Only score unconditional requests")
    total = used = limited = 0
    sets = [set() for _ in range(4)]
    for item in questions:
        key = item.system, item.user
        a, c, t = short[key], long[key], teacher[key]
        policy, retry, tokens = decide(a, c)
        total += tokens
        used += retry
        limited += not c[2]
        for group, (text, _, stop) in zip(sets, (a, c, policy, t), strict=True):
            if stop and text.strip() == item.target:
                group.add((item.pair, item.version))
    pairs = [{i for i, v in group if v == 0 and (i, 1) in group} for group in sets]
    return sets, pairs, total, used, limited


def milestones():
    for role in b.ROLES:
        for form in b.FORMS:
            yield n.native(role).location(role, form, b.LONG).with_suffix(".progress")


def entries(role):
    out = {}
    for form in b.FORMS:
        control = b.stage(role, form)
        trial = n.native(role).stage(role, form)
        teacher = b.test.cohort().reference(form)
        if (
            not teacher.marker(b.LONG).is_file()
            or not control.marker(b.DIRECT).is_file()
        ):
            continue
        long = opened(trial, b.LONG)
        if not long:
            continue
        short = opened(control, b.DIRECT)
        ref = opened(teacher, b.LONG)
        for skill in SKILLS:
            qs = [c for c in trial.panel.panel() if c.skill == skill]
            if len(qs) != 2 * q.N:
                raise ValueError("Incomplete skill")
            if all((v.system, v.user) in long for v in qs):
                out[form, skill] = scores(qs, short, long, ref)
    return out


def report():
    items, combined = [], []
    for role in b.ROLES:
        records = entries(role)
        for (form, skill), (sets, pairs, tokens, used, limited) in records.items():
            a, c, d, t = pairs
            items.append(
                row(
                    b.NAMES[role],
                    form,
                    skill,
                    len(sets[1]),
                    limited,
                    used,
                    tokens,
                    *map(len, pairs),
                    len(d - c),
                    len(c - d),
                    len(d & t),
                    len(t - d),
                )
            )
        for skill in SKILLS:
            available = tuple(s for s in b.FORMS if (s, skill) in records)
            for length in range(2, len(available) + 1):
                subset = available[:length]
                a, c, d, t = [
                    set.intersection(*group)
                    for group in zip(
                        *(records[s, skill][1] for s in subset), strict=True
                    )
                ]
                combined.append(
                    row(
                        b.NAMES[role],
                        skill,
                        len(subset),
                        len(a),
                        len(c),
                        len(d),
                        len(t),
                        len(t & d),
                        len(t - d),
                        len(d - c),
                        len(c - d),
                    )
                )
    if not items:
        return []
    return [
        "Interim results for each complete block of 48 single-turn decisions. Counts of pairs require both versions within that wording. Direct allows 24 tokens and long allows 768. Reserve replays the long reply if it stopped with nonempty text by token 744. Otherwise it spends up to 24 tokens on the recorded direct response. Retry counts these calls. Tokens count the generated tokens that policy would have consumed. A second prompt evaluation costs additional time. This replay assumes greedy prefixes remain unchanged under the earlier cutoff. No model gets the other model’s replies.",
        "",
        *table(
            "Model/Form/Skill/Long right/Limit/Retry/Tokens/Direct pairs/Long pairs/Reserve pairs/Teacher pairs/Gained/Lost/Kept/Lost teacher",
            items,
            3,
        ),
        *table(
            "Model/Skill/Forms/Direct across forms/Long across forms/Reserve across forms/Teacher across forms/Kept/Lost teacher/Gained/Lost",
            combined,
            2,
        ),
    ]
