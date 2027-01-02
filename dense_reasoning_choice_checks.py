"""Summarize the in-runtime swaps and the independent game challenge."""

import struct
from collections import Counter

import dense_reasoning_binding_edit as binding
import dense_reasoning_binding_switch as switch
import dense_reasoning_choice_game as g
import dense_reasoning_choice_swap as v
import dense_reasoning_protection as protect
import dense_reasoning_rule as rule
import dense_reasoning_rule_fresh as transfer
from dense_channel_report import table
from followups import row

SWAP = "which-channels-transmit-the-changed-decision"
GAME = "does-the-student-follow-the-rule-if-the-exits-trade-places"
FRESH = "does-the-exit-edit-transfer-to-unfamiliar-signals"


def milestones():
    for task in (*v.jobs(), *g.students(), g.teacher(), *transfer.jobs()):
        yield task.marker
    for unit in (g, transfer.game()):
        for pair in unit.parts():
            yield unit.trial(g.TEACHER, *pair).marker(g.DIRECT)


def effects(rank, arm):
    """Raw order is original, opposite, same. Report control minus opposite."""
    raw = (v.root(rank) / (arm + ".bin")).read_bytes()
    results = []
    for i in range(v.ROWS):
        start = i * v.probe.COUNT + v.WIDTH
        stats = [
            struct.unpack_from(
                "<4f", raw, 4 * (start + (j + 1) * (v.probe.DIM + 4) - 4)
            )
            for j in (0, 2, 1)
        ]
        results.append(
            [(int(idx), int(ok), gap, margin) for idx, ok, gap, margin in stats]
        )
    return [v.summarize(results[:48]), v.summarize(results[48:])]


def swaps():
    rows = []
    for rank in v.m.RANKS:
        if not v.marker(rank).exists():
            continue
        info = v.checked(rank)["trials"]
        for key in v.variants(rank):
            for panel, stats in zip(v.PANELS, effects(rank, key), strict=True):
                original = info[key]["stats"][panel]
                if stats[3] != -original[3] or stats[7:] != [
                    original[k] for k in (7, 9, 8)
                ]:
                    raise ValueError("Reversed intervention convention")
                rows.append(
                    row(
                        rank,
                        key,
                        panel,
                        *(f"{value:.4f}" for value in stats[:6]),
                        *stats[6:],
                    )
                )
    if not rows:
        return []
    return [
        f"**Which channels transmit the changed decision?** [Protocol](ACTIVATIONS.md#{SWAP}).",
        "",
        f'<a id="{SWAP}"></a>',
        "",
        "Each swap affects only the selected inputs at the last token. Opposite uses the paired example. Same moves the same distance toward a different example with the same teacher answer. The three margins use the teacher token against the opposite token. Effect is same minus opposite, averaged across 24 pairs. Positive counts pairs where that difference is positive. Final columns count pairs where both teacher tokens rank first in the entire vocabulary. The original rows use identical weights across rankings.",
        "",
        *table(
            "Selection/File/Set/Original/Same/Opposite/Effect/Low/High/Positive/Pairs original/Pairs same/Pairs opposite",
            rows,
            3,
        ),
    ]


def outcomes(arm, mode, game=g):
    """Require the correct scanner and both signals for every wording."""
    by_layout = {}
    measures = []
    for layout in g.LAYOUTS:
        opens, correct, inverted = ({*range(g.q.N)} for _ in range(3))
        calls = tokens = 0
        seconds = 0.0
        for form in g.b.FORMS:
            res, actions, answers, elapsed = game.trial(arm, layout, form).checked(mode)
            cases = game.cases(layout, form)
            mapping = dict(zip(g.q.advance(cases, actions), answers, strict=True))
            calls += len(actions) + len(answers)
            tokens += sum(n for _, n, _ in actions + answers)
            seconds += elapsed
            for case in cases:
                k = case.pair
                legal, success = res[case.skill, k, case.version]
                if not legal:
                    opens.discard(k)
                if not success:
                    correct.discard(k)
                text, _, stop = mapping.get(g.q.follow(case), ("", 0, False))
                if not stop or text.strip() != {"A": "B", "B": "A"}[case.target]:
                    inverted.discard(k)
        if not (correct | inverted) <= opens or correct & inverted:
            raise ValueError("Incompatible game results")
        by_layout[layout] = correct
        measures.append(
            row(
                arm,
                mode,
                layout,
                calls,
                tokens,
                f"{seconds:.1f}",
                len(opens),
                len(correct),
                len(inverted),
            )
        )
    by_layout["all"] = set.intersection(*by_layout.values())
    return by_layout, measures


def bias(arm, mode, layout, game=g):
    """Count paired responses on a room and wording, including failed scans."""
    counts = Counter()
    for form in g.b.FORMS:
        _, opening, final, _ = game.trial(arm, layout, form).checked(mode)
        cases = game.cases(layout, form)
        actions = dict(zip(g.q.advance(cases, opening), final, strict=True))
        for a, z in zip(cases[::2], cases[1::2], strict=True):
            u, v = sorted((a, z), key=lambda w: w.target)
            if g.q.follow(u) not in actions:
                counts["blocked"] += 1
                continue
            replies = [actions[g.q.follow(w)] for w in (u, v)]
            legal = all(
                stop and text.strip() in ("A", "B") for text, _, stop in replies
            )
            key = (
                "".join(text.strip() for text, _, _ in replies) if legal else "invalid"
            )
            counts[key] += 1
    return row(
        arm,
        mode,
        layout,
        *(counts[k] for k in ("AB", "AA", "BB", "BA", "invalid", "blocked")),
    )


def games(fresh=False):
    rows, totals, matched, costs = [], [], [], []
    summary = {}
    tendencies = []
    arms = (*(transfer.ARMS if fresh else (*g.ARMS, *rule.ARMS)), *protect.ARMS, *binding.ARMS, *switch.ARMS)
    for arm in (*arms, g.TEACHER):
        if arm in switch.ARMS:
            unit = switch.gameplay(fresh)
        elif arm in binding.ARMS:
            unit = binding.gameplay(fresh)
        elif arm in protect.ARMS:
            unit = protect.gameplay(fresh)
        else:
            unit = transfer.game() if fresh else rule.gameplay() if arm in rule.ARMS else g
        if unit.marker(arm).exists():
            info = unit.checked(arm)
            modes = unit.modes(arm)
        elif arm == g.TEACHER and all(
            unit.trial(arm, *pair).marker(g.DIRECT).exists() for pair in unit.parts()
        ):
            # The direct arm finishes first. outcomes() authenticates all twelve
            # records before any counts are returned. Never score a partial arm.
            modes = [g.DIRECT]
        else:
            continue
        if arm != g.TEACHER:
            costs.append(
                row(
                    arm,
                    g.e.s.TEXT,
                    info["bytes"],
                    info["peak"],
                    *(info["buffers"][k] for k in ("model", "KV", "compute")),
                    f"{info['start']:.2f}",
                )
            )
        for mode in modes:
            wins, measure = outcomes(arm, mode, unit)
            tendencies.extend(bias(arm, mode, k, unit) for k in g.LAYOUTS)
            rows.extend(measure)
            totals.append(row(arm, mode, *(len(x) for x in wins.values())))
            summary[arm, mode] = wins
    if not rows:
        return []
    for mode in g.modes(g.TEACHER):
        if (g.TEACHER, mode) not in summary:
            continue
        for arm in arms:
            if (arm, g.DIRECT) not in summary:
                continue
            for layout, goal in summary[g.TEACHER, mode].items():
                current = summary[arm, g.DIRECT][layout]
                matched.append(
                    row(
                        mode,
                        arm,
                        layout,
                        len(goal),
                        len(current & goal),
                        len(goal - current),
                        len(current - goal),
                    )
                )
    anchor = FRESH if fresh else GAME
    title = (
        "Does the exit edit transfer to unfamiliar signals?"
        if fresh
        else "Does the student follow the rule if the exits trade places?"
    )
    return [
        f"**{title}** [Protocol](ACTIVATIONS.md#{anchor}).",
        "",
        f'<a id="{anchor}"></a>',
        "",
        "The same 24 new rooms appear under all four layouts. Relabel exchanges the exit letters in the rules. Reverse changes the order of the two clauses. Both applies both operations. A room requires the correct scanner and both correct exits in all three wordings. All requires that result in every layout. Inverted requires both exits wrong in the opposite direction in every wording after a successful scan. No parser is used.",
        "",
        "Direct allows 24 tokens per move. Deliberating allows 768. Each teacher budget appears only after all twelve layout and wording combinations pass validation.",
        "",
        *table("File/Budget/Plain/Relabel/Reverse/Both/All", totals, 2),
        "The following table counts the 72 room and wording combinations in each layout. Each combination has two signals. A twice and B twice mean the model ignored the change in the required exit. The three wordings share a room.",
        "",
        *table(
            "File/Budget/Layout/Both right/A twice/B twice/Both inverted/Invalid exit/Failed scan",
            tendencies,
            3,
        ),
        *table(
            "File/Budget/Layout/Calls/Tokens/Seconds/Scanned/Solved/Inverted", rows, 3
        ),
        *table(
            "File/Parameters/Bytes/Server peak bytes/CUDA model MiB/KV MiB/Compute MiB/Startup seconds",
            costs,
            1,
        ),
        *(
            table(
                "Teacher budget/Direct student/Layout/Teacher solved/Kept/Lost/Student alone",
                matched,
                3,
            )
            if matched
            else [
                "The separate 120B reference is pending. Counts above measure independent play.",
                "",
            ]
        ),
    ]
