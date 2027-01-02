"""Report held decisions, paired successes, interactive stages, and teacher losses."""

import random

import dense_three_blind_source as source
import dense_three_blind_trial as z
from dense_channel_report import table
from followups import row

q, teacher, fit = z.panel, z.teacher, z.fit
TITLE = "**Does the 431 MB repair generalize to new reasoning and interactive tasks?**"
ANCHOR = "does-the-431-mb-repair-generalize-to-new-reasoning-and-interactive-tasks"


def milestones():
    yield source.DONE
    for m in teacher.MODES:
        yield teacher.marker(m)
    for c in z.MODELS:
        for a in z.ORDER:
            yield z.marker(c, a)


def sets(scores, skill):
    keys = {(i, j) for i in range(q.N) for j in (0, 1)}
    hits = {(i, j) for (k, i, j), (ok, right) in scores.items() if k == skill and right}
    legal = {(i, j) for (k, i, j), (ok, right) in scores.items() if k == skill and ok}
    if not hits <= legal <= keys:
        raise ValueError("Bad scoring")
    return hits, {i for i in range(q.N) if (i, 0) in hits and (i, 1) in hits}, legal


def interval(a, b):
    values = [
        sum(int((i, j) in a) - int((i, j) in b) for j in range(2)) for i in range(q.N)
    ]
    rng = random.Random(360501)
    samples = sorted(sum(rng.choices(values, k=q.N)) for _ in range(2000))
    return len(b - a), len(a - b), len(a) - len(b), samples[49], samples[1949]


def openings(initial, skill):
    """Count each distinct opening once, before revealing any observations."""
    questions = q.panel()
    prompts = dict(zip(q.first(questions), initial, strict=True))
    targets = {}
    for item in questions:
        if item.skill != skill:
            continue
        key = (item.system, item.user)
        target = item.move or item.target
        if targets.setdefault(key, target) != target:
            raise ValueError("Ambiguous opening")
    choices = set(targets.values())
    stopped = valid = right = 0
    for key, target in targets.items():
        text, _, finished = prompts[key]
        stopped += finished
        valid += finished and text.strip() in choices
        right += finished and text.strip() == target
    return len(targets), stopped, valid, right


def compare(results):
    refs = {k: v for (k, a), v in results.items() if a == "teacher"}
    summary, stages, earned, controls, retained, times = [], [], [], [], [], []
    moves = []
    unknown = {
        k: {
            (r.pair, r.version)
            for r in q.panel()
            if r.skill == k and r.target == "UNKNOWN"
        }
        for k in (q.READ, q.SEARCH)
    }
    for (model, a), record in results.items():
        scores, initial, answers, sec = record[:4]
        rows = [model, a]
        pair = [model, a]
        for k in q.SKILLS:
            right, both, legal = sets(scores, k)
            rows.append(len(right))
            pair.append(len(both))
            moves.append(row(model, a, k, *openings(initial, k)))
            if k in (*q.INTERACTIVE, q.READ):
                known = unknown.get(k, set())
                stages.append(
                    row(
                        model,
                        a,
                        k,
                        len(legal),
                        len(right),
                        len(right - known),
                        len(right & known) if known else "–",
                        len(both),
                    )
                )
            if a == "teacher":
                continue
            for mode, ref in refs.items():
                gold, gold_pairs, _ = sets(ref[0], k)
                retained.append(
                    row(
                        model,
                        a,
                        k,
                        mode,
                        len(gold),
                        len(gold & right),
                        len(gold - right),
                        len(right - gold),
                        len(gold_pairs),
                        len(gold_pairs & both),
                    )
                )
            for key in dict.fromkeys(
                ((model, fit.BASE), (z.plan.BASE, fit.BASE), (model, z.OFF))
            ):
                if key not in results or key == (model, a):
                    continue
                before = sets(results[key][0], k)[0]
                value = row(model, a, k, " ".join(key), *interval(right, before))
                controls.append(value)
        summary.append(row(*rows))
        earned.append(row(*pair))
        times.append(
            row(
                model,
                a,
                len(initial),
                len(answers),
                sum(n for _, n, _ in initial + answers),
                f"{sec:.2f}",
                f"{record[4]:.1f}" if len(record) > 4 else "–",
            )
        )
    titles = "/".join(q.SKILLS)
    return [
        "Each skill has 48 decisions. An exact answer must stop within budget. Intact is 491 MB. Joint and Single remove 32 or 64 further groups. Replay uses each model’s original controller. Weight doubles the detector. Both also formats evidence replies. Disabled zeros just the detector. Each teacher row uses the same problems and observations.",
        "",
        *table("Model/Condition/" + titles, summary, 2),
        "Complete pairs out of 24. Both answers must be correct. For lookup and game the same opening leads to two different observations requiring different responses.",
        "",
        *table("Model/Condition/" + titles, earned, 2),
        "First replies only. Stopped counts replies that ended within budget. Valid requires an exact allowed response and a stop. Right also requires the correct choice. For lookup and game, the 24 opening moves precede any observations.",
        "",
        *table("Model/Condition/Skill/Prompts/Stopped/Valid/Right", moves, 3),
        "Available counts branches reached with a correct action, or the 48 supplied readings. Two branches share one first action. Known counts successes requiring a definite answer. Unknown counts correct abstentions out of 16. Game reports winning exits. Reading and lookup use the same synthetic register data.",
        "",
        *table("Model/Condition/Skill/Available/Right/Known/Unknown/Pairs", stages, 3),
        "Teacher overlap by skill and budget. Missed counts correct teacher answers the student lost. Extra counts student successes on teacher errors. Pair counts use the same two-sided requirement.",
        "",
        *table(
            "Model/Condition/Skill/Teacher/Teacher right/Kept/Missed/Extra/Teacher pairs/Pairs kept",
            retained,
            4,
        ),
        "Changes relative to each stated control. Low and High show 95% intervals from 2,000 draws of whole pairs within a skill. They do not establish equivalence.",
        "",
        *table(
            "Model/Condition/Skill/Against/Lost/Gained/Change/Low/High", controls, 4
        ),
        "Each model received the same 288 distinct initial requests. The number of follow-ups depends on its first actions. Compact model generation seconds and peak RSS include repeat checks. Reference seconds cover generation. Tokens exclude repeats. A fast rejection can shorten the run.",
        "",
        *table("Model/Condition/Initial/Follow-ups/Tokens/Seconds/RSS MiB", times, 2),
    ]


def report():
    results = {}
    pending = []
    for mode in teacher.MODES:
        if teacher.marker(mode).exists():
            results[mode, "teacher"] = teacher.checked(mode)
    if source.DONE.exists():
        results["3B", "original"] = source.checked()
    for c in z.MODELS:
        arms = [a for a in z.ORDER if z.marker(c, a).exists()]
        if arms != list(z.ORDER[: len(arms)]):
            raise ValueError("Missing control")
        if arms and fit.RESET not in arms:
            pending.append(c)
        for a in arms:
            value = z.checked(c, a)
            if a != fit.RESET:
                results[c, a] = value
    if not results:
        return []
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "An independent, closed simulation. All students and the direct teacher have 24 tokens per turn. The deliberating 120B teacher has up to 768 including reasoning. The original 3B reference uses the unmodified Ministral checkpoint and its own runtime. The benchmark contains no live web requests. Each model acts on its own observations.",
        "",
        (
            "Awaiting exact restoration for " + ", ".join(pending) + "."
            if pending
            else "All displayed student rollbacks are verified."
        ),
        "",
        *compare(results),
    ]
