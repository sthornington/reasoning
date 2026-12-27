"""Summarize fresh autonomous runs without publishing answers or button histories."""

from statistics import mean

import live_reserve as study
from condition_report import interval
from followups import row
from reasoning_guard_report import TITLES
from width_study import read


def game_stages(games):
    # The first two replies must be distinct legal moves. Only the final reply can win.
    return [
        sum(
            len(g["moves"]) == n and g["done"] == done and not g["correct"]
            for g in games
        )
        for n in range(3)
        for done in (False, True)
    ] + [sum(g["correct"] for g in games)]


def teacher_changes(title, teacher, original, updated, groups, data):
    """Partition teacher successes. A finished error takes priority over a cutoff."""
    no_errors, _ = study.paired_questions(
        study.fresh(), {r["uid"]: r["correct"] or not r["done"] for r in data["rows"]}
    )
    pending = {k for k, ok in no_errors.items() if ok}
    game_pending = {g["uid"] for g in data["games"] if not g["done"]}
    for category, ids in [("pairs", teacher[0]), *groups.items(), ("game", teacher[1])]:
        game = category == "game"
        selected = set(ids)
        targets = teacher[game] & selected
        prior = original[game] & targets
        final = updated[game] & targets
        missed = targets - final
        timed = missed & (game_pending if game else pending)
        label = "All pairs" if category == "pairs" else TITLES[category]
        others = updated[game] - teacher[game]
        if category != "pairs" and not game:
            others &= selected
        yield row(
            title,
            label,
            len(targets),
            len(prior),
            len(final - prior),
            len(prior - final),
            len(final),
            len(timed),
            len(missed - timed),
            len(others),
        )


def report():
    rows = []
    transitions = []
    successful = {}
    retention = []
    recovered = []
    skills = []
    comparisons = []
    stages = []
    teacher = None
    for role, title in study.LABELS.items():
        original = None
        for mode in study.MODES if role != "teacher" else ("ordinary",):
            path = study.path(role, mode)
            if not path.is_file():
                continue
            data = read(path)
            hits, pairs, groups = study.check(data, study.spec(role, mode))
            saved = {k for k, v in pairs.items() if v}
            games = {r["uid"] for r in data["games"] if r["correct"]}
            stages.append(row(title, mode, *game_stages(data["games"])))
            successful[role, mode] = (saved, games)
            if role == "teacher":
                teacher = (saved, games)

            def missed(index, won, teacher=teacher):
                return len(teacher[index] - won) if teacher is not None else "–"

            times = data["calls"]
            tokens = [n for _, items in times for n, _ in items]
            forced = sum(
                s != "native" and s != "closed" for _, items in times for _, s in items
            )
            rows.append(
                row(
                    title,
                    mode,
                    sum(hits.values()),
                    len(saved),
                    missed(0, saved),
                    len(games),
                    missed(1, games),
                    sum(not r["done"] for r in data["rows"]),
                    forced,
                    f"{sum(tokens):,}",
                    f"{sum(x for x, _ in times):.1f}",
                    f"{sum(data['buffers'].values()):,.0f}" if data["buffers"] else "–",
                )
            )
            if mode == "ordinary":
                original = saved, games, data["rows"]
                continue
            if original is None:
                raise ValueError("Missing independent ordinary run")
            before, previous_games, prior = original
            if teacher is not None:
                recovered.extend(
                    teacher_changes(
                        title, teacher, original[:2], (saved, games), groups, data
                    )
                )
            matched = list(zip(prior, data["rows"], strict=True))
            first_timeouts = [v for u, v in matched if not u["done"]]
            transitions.append(
                row(
                    title,
                    len(first_timeouts),
                    sum(x["done"] for x in first_timeouts),
                    sum(x["correct"] for x in first_timeouts),
                    sum(
                        u["done"] and not u["correct"] and v["correct"]
                        for u, v in matched
                    ),
                    sum(u["correct"] and not v["correct"] for u, v in matched),
                    sum(u["correct"] and v["correct"] for u, v in matched),
                )
            )
            delta = [100 * (int(k in saved) - int(k in before)) for k in pairs]
            comparisons.append(
                row(
                    title,
                    len(saved - before),
                    len(before - saved),
                    f"{mean(delta):+.2f}",
                    interval(delta) if any(delta) else "No differences observed",
                    len(games - previous_games),
                    len(previous_games - games),
                )
            )
            for k, keys in groups.items():
                ids = set(keys)
                skills.append(
                    row(
                        title,
                        TITLES[k],
                        len(before & ids),
                        len(saved & ids),
                        len((saved - before) & ids),
                        len((before - saved) & ids),
                        len((teacher[0] - saved) & ids) if teacher is not None else "–",
                    )
                )
    if not rows:
        return []
    out = [
        "### Does reserving the answer work on fresh questions?",
        "",
        "We [test the live controller](ACTIVATIONS.md#can-an-answer-deadline-work-in-a-live-deployment) on 112 new pairs and 24 new games. Student policies use separate server launches and independent generations. Reserve starts the final answer after 741 tokens if work is still open, using three markers and up to 24 answer tokens. No prompt includes another model’s work. Every reply fits in 768 tokens. Missing counts 120B successes the student loses under the same cap. A dash means a comparison is unavailable.",
        "",
        "Cut counts unfinished questions. Forced includes all calls that received markers, including game moves. Tokens include fixed closing markers. Seconds cover generation calls on the GB10, including the second call where needed. They exclude server start and model loading. Student memory sums the reported model, compute and cache buffers in MiB. Tokenizers and batching differ between teacher and students.",
        "",
        "| Model | Policy | Right /224 | Pairs /112 | Missing | Games /24 | Missing games | Cut | Forced | Tokens | Seconds | GPU MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Every game ends in one of seven ways. Cut means the answer was unfinished at that move. Invalid means a finished response failed to name a new legal button. Wrong means the model tested two different buttons and gave an incorrect or unusable final sequence.",
        "",
        "| Model | Policy | First cut | First invalid | Second cut | Second invalid | Final cut | Wrong | Won |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *stages,
        "",
    ]
    if comparisons:
        out += [
            "Changes compare reserve with ordinary generation in the same file. The exploratory interval resamples 112 pairs 2,000 times.",
            "",
            "| Model | Pairs gained | Lost | Net pp | 95% interval | Games gained | Lost |",
            "|---|---:|---:|---:|---|---:|---:|",
            *comparisons,
            "",
            "The two runs can follow different paths. Of the individual questions that timed out in the ordinary run, how many finished and how many were correct with a deadline? The next three columns count changes among previously finished answers. Games are separate.",
            "",
            "| Model | Earlier cut | Now finished | Now right | Wrong to right | Right lost | Right kept |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *transitions,
            "",
            "| Model | Skill | Ordinary /16 | Reserve /16 | Gained | Lost | Missing |",
            "|---|---|---:|---:|---:|---:|---:|",
            *skills,
            "",
        ]
    for role, ref in [
        ("small", "core"),
        *((a, "wide") for a in study.PRECISION if a != "wide"),
        *((a, "aligned") for a in study.PRECISION if a.startswith("order-")),
    ]:
        for mode in study.MODES:
            if (ref, mode) not in successful or (role, mode) not in successful:
                continue
            metrics = []
            for left, right in zip(
                successful[ref, mode], successful[role, mode], strict=True
            ):
                metrics.extend(
                    (len(left & right), len(left - right), len(right - left))
                )
            retention.append(row(study.LABELS[ref], study.LABELS[role], mode, *metrics))
    if recovered:
        out += [
            "### Which fresh teacher successes did the deadline recover?",
            "",
            "Teacher counts pairs or games solved by the 120B model. The next six columns follow those same cases on the student. Ordinary plus recovered minus lost gives shared successes with a deadline. An error means at least one completed reply was wrong or invalid. Cut means the only observed failure was an unfinished reply. Student only counts successes with a deadline that the teacher missed. These cannot offset missed teacher successes.",
            "",
            "| Student | Skill | Teacher | Ordinary | Recovered | Lost | Shared | Cut | Error | Student only |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *recovered,
            "",
        ]
    if retention:
        out.extend(
            [
                "Under a fixed policy, how many successes of each starting file did the next file keep, lose or add? The 1.96B model starts from 3.22B. We compare each channel ordering with the 3.43B Q4 reference and the aligned Q2 file at identical storage.",
                "",
                "| Source | File | Policy | Pairs kept | Lost | New | Games kept | Lost | New |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
                *retention,
                "",
            ]
        )
    return out
