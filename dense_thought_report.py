"""Report free decisions and separate, replayed interventions on training prompts."""

from statistics import mean, median

import dense_interior_report as r
import dense_thought_target as h
from followups import row
from skills_probe import digest

a, t, s = h.a, h.t, h.s


def correct(items, rows):
    if len(items) != len(rows):
        raise ValueError("Different questions")
    return {
        i
        for i, (q, (answer, _, done, closed)) in enumerate(
            zip(items, rows, strict=True)
        )
        if done and closed and answer == ("YES" if q.yes else "NO")
    }


def groups(hits, ix):
    return {i // 4 for i in ix if i % 4 == 0 and set(range(i, i + 4)) <= hits}


def reference(k, cfg):
    if k == h.TRAIN:
        cases = t.panels()
        return t.checked(t.config(cases), cases, k)["runs"]
    return a.checked(cfg["instrument"], k)["runs"]


def comparison(k, items, rows, prior):
    results = []
    solved = correct(items, rows)
    for domain in ("all", *t.c.DOMAINS):
        ix = [i for i, q in enumerate(items) if domain == "all" or q.domain == domain]
        _, before, _, _ = r.stats(items, prior, ix)
        hit = solved.intersection(ix)
        results.append(
            row(
                k,
                domain,
                len(ix),
                len(before),
                len(hit),
                len(hit - before),
                len(before - hit),
                sum(not rows[i][2] for i in ix),
                sum(rows[i][2] and not rows[i][0] for i in ix),
                len(groups(hit, ix)),
                f"{mean(rows[i][1] for i in ix):.1f}",
            )
        )
    return results


def effects(items, comparison_runs):
    changes = []
    lines = [
        "### Did the eight directions still affect the teacher after deliberation?",
        "",
        "These interventions replay training contexts only. Each context ends before the final answer, using the same two-token response prefix. The after condition includes the teacher’s earlier work. Intact is captured with hooks active. Ordinary runs without hooks. Each drop is the decrease in mean score favoring the right answer when the designated change is removed. Drift measures ordinary variation across unmodified comparisons.",
        "",
        "| Context | Run | Ordinary | Intact | Removed | Scrambled | Drop | Scrambled drop | Drift |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, runs in comparison_runs.items():
        _, drift = r.noise(items, runs)
        for j, run in enumerate(runs, 1):
            vals = {key: r.stats(items, run[key], range(len(items))) for key in a.MODES}
            kept = vals[s.OPEN][1]
            for key, label in ((t.CORE, "Remove eight"), (t.RANDOM, "Scrambled")):
                after = vals[key][1]
                margins = [
                    [v if q.yes else -v for q, v in zip(items, run[k], strict=True)]
                    for k in (s.OPEN, key)
                ]
                changes.append(
                    row(
                        name,
                        j,
                        label,
                        *(f"{median(m):.3f}" for m in margins),
                        f"{min(margins[1]):.3f}",
                        len(after - kept),
                        len(kept - after),
                    )
                )
            lines.append(
                row(
                    name,
                    j,
                    *[len(vals[k][1]) for k in (s.REPLAY, s.OPEN, t.CORE, t.RANDOM)],
                    *[
                        f"{vals[s.OPEN][0] - vals[k][0]:.4f}"
                        for k in (t.CORE, t.RANDOM)
                    ],
                    f"{drift:.4f}",
                )
            )
    return [
        *lines,
        "",
        "The margin is the score for the right answer minus the score for the other answer. A positive margin favors the right answer. Gains and losses compare each modified decision with the intact capture. Both after runs replay the same generated work. They repeat the intervention, with the order reversed in the second run.",
        "",
        "| Context | Run | Intervention | Median intact | Median changed | Minimum changed | Gained | Lost |",
        "|---|---:|---|" + "---:|" * 5,
        *changes,
        "",
    ]


def report():
    if not h.marker(h.ORDER[0]).is_file():
        return []
    if h.DONE.exists():
        h.complete()
    cfg = h.config()
    out = [
        "### How did the same teacher answer with time to think?",
        "",
        "The [paired comparison](ACTIVATIONS.md#does-the-teacher-supply-a-better-target-after-thinking) uses identical questions. Immediate ranks two tokens in the first unmodified run. Deliberating allows up to 768 generated tokens and requires a finished YES or NO. Both the work allowance and answer format change. Lookup asks whether more information is needed. No search takes place. Groups count four correct variants during deliberation. Fit is for training only.",
        "",
        "| Wording | Family | N | Immediate | Deliberating | Gained | Lost | Timed out | Other invalid | Groups | Mean tokens |",
        "|---|---|" + "---:|" * 9,
    ]
    costs = []
    later = []
    for k, items in h.cases().items():
        if not h.marker(k).is_file():
            break
        doc = h.checked(cfg, k)
        if doc["prompts"] != digest([q.prompt for q in items]):
            raise ValueError("Unpaired teacher results")
        prior = reference(k, cfg)
        rows = doc["rows"]
        out.extend(comparison(k, items, rows, prior[0][s.REPLAY]))
        costs.append(
            row(
                k,
                len(rows),
                sum(z[1] for z in rows),
                sum(not z[3] for z in rows),
                f"{doc['seconds']:.2f}",
            )
        )
        if k == h.TRAIN:
            later = effects(items, {"Before": prior, "After": doc["runs"]})
    return [
        *out,
        "",
        "Seconds exclude loading. Fit includes both intervention passes, so its timing cannot be compared directly with ordinary generation.",
        "",
        "| Wording | N | Generated tokens | Work did not close | Seconds |",
        "|---|---:|---:|---:|---:|",
        *costs,
        "",
        *later,
    ]
