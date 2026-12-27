"""Within-problem effects for the four verified combinations of two MLP groups."""

import random
from collections import defaultdict
from statistics import mean

from conditional_swap import SCAN, model, sources
from inquiry import cases
from loop_tasks import puzzles
from subtraction import EVAL, ROOT, tasks
from subtraction_report import hiking_families
from teacher_report import paired_questions, scores
from training_sets import sets
from width_study import ROOT as WIDTH
from width_study import SEEDS, read


def interaction(outcomes, clusters):
    if len(outcomes) != 4 or not clusters:
        raise ValueError("Need four outcomes and sampling groups")
    if any(set(v) != set(clusters) for v in outcomes):
        raise ValueError("Unpaired decisions")
    by_block = defaultdict(list)
    unique = both = 0
    for key, unit in clusters.items():
        a, b, c, d = [v[key] for v in outcomes]
        if not all(x in (0, 1) for x in (a, b, c, d)):
            raise ValueError("Expected binary outcomes")
        unique += int(d and not (a or b or c))
        both += int(d and b and c and not a)
        by_block[unit].append(int(d) - int(c) - int(b) + int(a))
    if len({len(v) for v in by_block.values()}) != 1:
        raise ValueError("Unequal group sizes")
    means = [mean(v) for v in by_block.values()]
    rng = random.Random(778001)
    n = len(means)
    samples = sorted(sum(rng.choices(means, k=n)) / n for _ in range(2000))
    return unique, both, mean(means), samples[50], samples[-51]


def outcomes(name, grounded):
    path = WIDTH / name
    hiking = hiking_families(ROOT / name)[0]
    exact = {}
    for tag in EVAL:
        qs = tasks(tag)
        correct = scores(read(ROOT / name / f"{tag}.json"), qs)
        for i, q in enumerate(qs):
            if q.domain == "after":
                exact[tag, i // 4, i % 4] = correct[q.uid]
    route = puzzles("fresh")
    pairs, _ = paired_questions(route, scores(read(path / "fresh.json"), route))
    return {
        "Hiking families": hiking,
        "Two-day answers": exact,
        "Earlier reasoning": scores(read(path / "previous.json"), sets()["dev"]),
        "Archive decisions": grounded(path / "decisions.json", "dev"),
        "Routing pairs": pairs,
    }


def results(grounded):
    lines = []
    for seed in SEEDS:
        first, last = sources(seed)
        names = (first, model(seed, "top"), model(seed, "rest"), last)
        if not all((ROOT / n / "complete.json").exists() for n in names):
            continue
        record = read(SCAN / str(seed) / "complete.json")
        selected = record["selected"]
        if sorted(selected["top"] + selected["rest"]) != list(range(26)):
            raise ValueError("Not a full partition")
        fingerprints = [
            record["parents"][0],
            record["outputs"]["top"],
            record["outputs"]["rest"],
            record["parents"][1],
        ]
        for name, identity in zip(names, fingerprints, strict=True):
            if (
                read(ROOT / name / "complete.json")
                != {"identity": identity, "budget": 12}
                or read(WIDTH / name / "screen.json")["digest"] != identity
            ):
                raise ValueError("Unmatched transfer")
        panels = [outcomes(n, grounded) for n in names]
        for title, base in panels[0].items():
            if title == "Two-day answers":
                groups = {k: k[:2] for k in base}
            elif title == "Archive decisions":
                groups = {q.uid: q.family for q in cases("dev")}
            else:
                groups = {k: k for k in base}
            scores_by_arm = [p[title] for p in panels]
            only, either, delta, lo, hi = interaction(scores_by_arm, groups)
            totals = " | ".join(str(sum(p.values())) for p in scores_by_arm)
            lines.append(
                f"| {title} · {seed} | {len(base)} | {totals} | {only} | {either} | {100 * delta:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}) |"
            )
    if not lines:
        return []
    return [
        "## Do the two groups need each other?",
        "",
        "Start with Energy. Replace the selected six feed-forward blocks, the other twenty, or all 26 using Conditional. Each column counts successes on the same items. Joint only counts cases that pass only with all 26 replaced. Either counts cases where both partial replacements and the full replacement pass but Energy fails.",
        "",
        "| Test | Items | Energy | Six | Twenty | All | Joint only | Either | Interaction points (95%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "Interaction is the change from adding the six when the other twenty are already present, minus the change from adding the six to Energy. Positive values indicate a larger benefit in the presence of the other twenty. We resample whole hiking or archive families, individual earlier reasoning questions and routing pairs 2,000 times. The two-day row scores individual responses from the hiking families. This is a second view of the same evidence.",
        "",
        "A threshold for a correct answer can itself create an interaction. This analysis describes behavior for these particular sets of weights and cannot establish a physical dependence between individual neurons.",
        "",
    ]
