"""Do order changes displace as many successes as changing the four rows?"""

import dense_request_order as b
from followups import row


def change(gold, before, after):
    return [
        len(before),
        len(after),
        len(gold),
        len(gold & after),
        len(gold - after),
        len((after - before) & gold),
        len((before - after) & gold),
        len(after ^ before),
    ]


def repeat(gold, old, new):
    def edits(sets):
        a, z = sets
        return gold & (z - a), gold & (a - z)

    (x, y), (z, w) = edits(old), edits(new)
    return [
        len(x),
        len(z),
        len(x & z),
        len(y),
        len(w),
        len(y & w),
        len(x & w) + len(y & z),
    ]


def split(scores, draws):
    return {
        **scores,
        **{f"draw {index}": scores["unaided"] & d for index, d in enumerate(draws, 1)},
    }


def answer(rec):
    value = rec[0]
    return value["done"], value["pred"].strip().casefold()


def by_state(a, z):
    """Describe post-generation strata without treating stopping as randomized."""
    if set(a) != set(z):
        raise ValueError("Changed cases")
    out = {}
    for j, (x, xcall) in a.items():
        y, ycall = z[j]
        if x["domain"] != y["domain"]:
            raise ValueError("Changed domain")
        state = xcall[1] if xcall[1] == ycall[1] else "different"
        for skill in ("all", x["domain"]):
            bucket = out.setdefault((skill, state), [0] * 6)
            item = (
                1,
                answer(a[j]) != answer(z[j]),
                x["correct"] and y["correct"],
                y["correct"] and not x["correct"],
                x["correct"] and not y["correct"],
                not x["correct"] and not y["correct"],
            )
            for i, count in enumerate(item):
                bucket[i] += int(count)
    return out


def compare_calls(x, y):
    _, a, g, _ = x
    _, z, h, _ = y
    if set(a) != set(z) or set(g) != set(h):
        raise ValueError("Changed cases")

    return [
        sum(answer(a[j]) != answer(z[j]) for j in a),
        sum(a[j] != z[j] for j in a),
        sum(g[j] != h[j] for j in g),
        "yes" if x == y else "no",
    ]


def report():
    if not b.marker(b.DUAL, b.CHANGED).exists():
        return []
    panel = b.h.dataset()
    draws = [
        {q.uid.rsplit("-", 1)[0] for q in panel[0][0][i : i + 112]} for i in (0, 112)
    ]
    if any(len(d) != 56 for d in draws) or draws[0] & draws[1]:
        raise ValueError("Changed draw")
    teacher = split(b.h.checked(b.h.TEACHER, panel), draws)
    skills = ("unaided", "draw 1", "draw 2", *b.h.UNAIDED, "evidence", "games")
    families = {}
    rows, changes, edits, agreement = [], [], [], []
    states, stable = [], []
    for arm in b.ARMS:
        ref = b.checked(arm, b.FIRST, panel)
        original = split(ref[0], draws)
        families[arm, b.FIRST] = original
        for run in (b.CHANGED, b.REPEAT):
            file = b.marker(arm, run)
            if not file.exists():
                continue
            data = b.checked(arm, run, panel)
            current = split(data[0], draws)
            families[arm, run] = current
            calls = compare_calls(ref, data)
            if run == b.CHANGED:
                groups = by_state(ref[1], data[1])
                total = sum(v[1] for (skill, _), v in groups.items() if skill == "all")
                if total != calls[0]:
                    raise ValueError("Missing answers")
                states.extend(
                    row(arm, skill, state, *values)
                    for (skill, state), values in sorted(groups.items())
                )
            rows.append(
                row(
                    arm,
                    run,
                    *calls[:3],
                    "–" if run == b.CHANGED else calls[3],
                )
            )
            for skill in skills:
                changes.append(
                    row(
                        arm,
                        run,
                        skill,
                        *change(teacher[skill], original[skill], current[skill]),
                    )
                )
    for run in (b.FIRST, b.CHANGED, b.REPEAT):
        if (b.JOINT, run) not in families:
            continue
        for skill in skills:
            before, after = (families[arm, run][skill] for arm in b.ARMS)
            edits.append(row(run, skill, *change(teacher[skill], before, after)))
            if run == b.CHANGED:
                old = tuple(families[arm, b.FIRST][skill] for arm in b.ARMS)
                agreement.append(
                    row(skill, *repeat(teacher[skill], old, (before, after)))
                )
                stable.append(
                    row(skill, *change(teacher[skill], old[0] & before, old[1] & after))
                )
    header = "| Before | After | Teacher | Kept | Missed | Gained | Lost | Changed |"
    lines = [
        "### Which gains repeat after shuffling the requests?",
        "",
        "The [order check](ACTIVATIONS.md#do-the-same-reasoning-gains-survive-a-change-in-request-order) changes only the order of questions and games sent through the original 12-slot runner. Each file has 768 tokens per turn. Joint is the selective layer 13 edit. First is the previous run, Mixed is the shuffled run and Replay reopens the original order. These are the same tasks under different batching conditions. The 120B reference is fixed.",
        "",
        "Answers counts individual questions that changed completion status or normalized response. Records includes any change to the exact response, length or termination. Games counts changed moves or outcomes after restoring game identities. Exact replay also requires the same call lengths and termination flags for games. Timing is excluded.",
        "",
        "| File | Order | Answers /224 | Records /224 | Games /24 | Exact replay |",
        "|---|---|---:|---:|---:|---|",
        *rows,
        "",
        "Within a file, compare First with each subsequent run. Before and After count all correct pairs or games. Kept and Missed partition teacher successes in After. Gained and Lost count changes on teacher successes alone. Changed counts every case with a different success status. Unaided covers 96 pairs and includes both draws of 48 each. Each skill and evidence have 16 pairs. Games has 24 cases.",
        "",
        "| File | Order | Test " + header,
        "|---|---|---|" + "---:|" * 8,
        *changes,
        "",
        "Within an order, compare Dual with Joint. The same columns now describe the effect of the four-row edit.",
        "",
        "| Order | Test " + header,
        "|---|---|" + "---:|" * 8,
        *edits,
        "",
    ]
    if agreement:
        lines.extend(
            [
                "Repeat counts the same teacher successes gained or lost by editing in both First and Mixed. Reversed counts cases gained in one order and lost in the other.",
                "",
                "| Test | Gains first | Gains mixed | Repeat | Losses first | Losses mixed | Repeat | Reversed |",
                "|---|" + "---:|" * 7,
                *agreement,
                "",
                "Require each file to solve the same item in both request orders. Before counts these stable successes for Dual and After counts them for Joint. A gain here can arise by making an intermittent success consistent. The stricter Repeat column above requires two direct wins over Dual on the same item.",
                "",
                "| Test " + header,
                "|---|" + "---:|" * 8,
                *stable,
                "",
            ]
        )
    lines.extend(
        [
            "Where did the individual answers change? This exploratory breakdown compares the original and shuffled orders. Closed means voluntary closure both times, Limit means the runner requested the answer at the work limit both times, Early means termination before closure both times and Different means two different stopping states. These groups are determined after generation. Task difficulty and other factors can influence both stopping and agreement.",
            "",
            "Changed counts different normalized responses or completion status. Both, Gained, Lost and Neither divide questions by correctness. Two different wrong answers count as Changed and Neither. All includes the seven individual skills.",
            "",
            "| File | Skill | State | Questions | Changed | Both | Gained | Lost | Neither |",
            "|---|---|---|" + "---:|" * 6,
            *states,
            "",
        ]
    )
    return lines
