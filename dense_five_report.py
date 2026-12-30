"""Compare distilling the counting process with the original controller."""

from statistics import mean

import dense_alias_report as alias
import dense_five_trial as trial
from followups import row
from width_study import read

s, p = trial.s, trial.p
PRIOR = p.fit.BONUS


def reference(parts):
    results = p.checked(PRIOR)
    data = read(p.marker(PRIOR))["data"]
    judgments = [x for t in parts for x in s.a.prompts(t)]
    counts = [
        s.r.count_prompt(bits[i : i + 4])
        for bits, _, _ in results
        for i in range(0, 16, 4)
    ]
    choices = [
        s.r.choice_prompt(v, t[1]) for t, (_, v, _) in zip(parts, results, strict=True)
    ]
    costs = [0] * len(parts)
    for stage, ps, n in (
        ("judge", judgments, 16),
        ("count", counts, 4),
        ("choose", choices, 1),
    ):
        for i, (length, _, _) in enumerate(s.unpack(ps, data[stage])):
            costs[i // n] += length
    return [
        (numbers, pred, cost)
        for (_, numbers, pred), cost in zip(results, costs, strict=True)
    ], data


def score(parts, keys, results):
    hit = []
    verified = []
    num = 0
    totals = 0
    for t, key, (numbers, pred, _) in zip(parts, keys, results, strict=True):
        truth = s.fit.f.truth(t)
        correct = [sum(truth[j : j + 4]) for j in range(0, 16, 4)]
        if [x for x, v in zip(t[0], correct, strict=True) if v == t[1]] != [key]:
            raise ValueError("Reference puzzle changed")
        num += sum(x == y for x, y in zip(correct, numbers, strict=True))
        totals += numbers == correct
        hit.append(pred == key)
        verified.append(pred == key and numbers == correct)
    return (
        num,
        totals,
        sum(hit),
        alias.audit.solved(hit, 4),
        alias.audit.solved(verified, 4),
    )


def report():
    if not trial.marker(trial.BASE).exists():
        return []
    parts = p.inputs()
    panel = p.s.checked()
    keys = [q[2] for i in (0, 1) for q in panel[i::2]]
    keys.extend(
        t[0][original[0].index(k)]
        for t, original, k in zip(parts[136:], parts[:68], keys[:68], strict=True)
    )
    teacher, _ = alias.measure(alias.d.TEACHER)
    gold = [m["groups"] for m in teacher]
    gold.append(gold[0] & gold[1])
    info = trial.fit.checked()
    lines = []
    costs = []
    verified = {}
    for k in ("21 steps", *trial.ORDER):
        if k == "21 steps":
            values, data = reference(parts)
            baseline, _ = alias.measure(PRIOR)
            verified = {j: v["verified"] for j, v in enumerate(baseline)}
            extra = s.fit.f.records()["files"][s.fit.BASE]["bytes"]
        else:
            if not trial.marker(k).exists():
                break
            values = trial.checked(k)
            data = read(trial.marker(k))["data"]
            extra = info["files"][k]["bytes"] if k in trial.fit.ARMS else 0
        for j, name in enumerate(alias.LABELS):
            u = slice(j * 68, (j + 1) * 68)
            num, totals, right, wins, complete = score(parts[u], keys[u], values[u])
            if k == "21 steps" and not verified[j] <= complete:
                raise ValueError("Changed count reference")
            lines.append(
                row(
                    k,
                    name,
                    num,
                    totals,
                    right,
                    len(wins),
                    len(complete),
                    len(gold[j] - wins),
                    len(verified[j]),
                    len(verified[j] - complete),
                )
            )
        costs.append(
            row(
                k,
                f"{extra:,}",
                f"{mean(v[2] for v in values):.1f}",
                sum(len(b["rows"]) for b in data.values()),
                sum(x[0] for b in data.values() for x in b["rows"]),
                f"{sum(v['seconds'] for v in data.values()):.2f}",
            )
        )
    return [
        "### Can five decisions preserve the verified wins?",
        "",
        "The [shorter controller](ACTIVATIONS.md#can-the-student-compress-21-decisions-into-five) asks the student for four counts and one final choice. The earlier truth adapter with its count bonus generated the training scores for 1,536 inputs. Each new adapter adds 46,080 parameters to the unedited 1.52 GB student. Scores fits the count logits. Paired emphasizes differences under a changed clue. Shuffled reassigns those targets to different candidates. Prior applies the average score change without an adapter. Reopen checks the bare replay.",
        "",
        "Counts compares each predicted count with the puzzle’s true count. All four requires four correct counts in one puzzle. Complete requires correct counts and answers on every question of a group. Missed counts the teacher’s group wins absent from the final choices. Reference counts 21-step groups with every individual judgment, count and choice correct. Lost counts those groups where the new method missed a count or a choice. Fixed uses the teacher wins common to both presentations.",
        "",
        "| File | Form | Counts /272 | All four /68 | Right /68 | Groups /17 | Complete | Missed | Reference | Lost |",
        "|---|---|" + "---:|" * 8,
        *lines,
        "",
        "Tokens per puzzle counts every decision separately before reuse. Calls and total tokens reflect reuse of identical prompts across 204 questions. Seconds include launches and internal replay checks, which are excluded from the call and token totals.",
        "",
        "| File | Extra bytes | Tokens per puzzle | Calls | Total tokens | Seconds |",
        "|---|" + "---:|" * 5,
        *costs,
        "",
    ]
