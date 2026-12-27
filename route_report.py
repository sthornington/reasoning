"""Aggregate only completed matched-map measurements and verified weight transplants."""

from dataclasses import asdict
from statistics import correlation, mean

from inquiry import cases
from loop_tasks import SOURCE, puzzles
from loop_trial import SEEDS
from route_transfer import ARMS, ROOT, SPLITS, read
from skills_probe import LAB, digest
from teacher_report import paired_questions, scores, transitions
from training_sets import sets

TITLES = {
    "all": "All updates",
    "top": "Selected six",
    "random": "Random six",
    "weak": "Weakest six",
    "recurrent": "Repeated six",
    "norm": "Largest six",
    "rest": "Other twenty",
}


def routes(folder, questions):
    results = []
    for split in SPLITS:
        data = read(folder / f"{split}.json")
        if data["budget"] != 1 or data["teacher"] != (folder.name == "teacher"):
            raise ValueError("Wrong one-token setting")
        binary, parts = paired_questions(
            questions[split], scores(data, questions[split])
        )
        results.append({k.removeprefix(split + "-"): v for k, v in binary.items()})
    a, b = results
    if a.keys() != b.keys():
        raise ValueError("Unmatched maps")
    stable = {k: a[k] * b[k] for k in a}
    groups = {
        kind: [k.removeprefix(SPLITS[-1] + "-") for k in keys]
        for kind, keys in parts.items()
    }
    return (
        stable,
        [
            sum(a.values()),
            sum(b.values()),
            sum(stable.values()),
            sum(stable[k] for k in groups["hop6"]),
        ],
        groups,
    )


def sources():
    yield "teacher", "120B direct", ROOT / "teacher"
    yield "base", "Starting student", ROOT / SOURCE
    for seed in SEEDS:
        yield f"{seed}/plain", f"Single pass · {seed}", ROOT / f"loop_plain_{seed}"
        for arm in ARMS:
            yield f"{seed}/{arm}", f"{TITLES[arm]} · {seed}", ROOT / str(seed) / arm


def repeatability(rows):
    """Rows are paired across the same maps. Both seeds must pass both phrasings."""
    if "teacher" not in rows or "base" not in rows:
        return []

    def hits(key):
        return {k for k, v in rows[key][1].items() if v}

    base = hits("base")
    teacher = hits("teacher")
    lines = []
    for key, name in [("plain", "Single pass"), *TITLES.items()]:
        ids = [f"{seed}/{key}" for seed in SEEDS]
        if not all(key in rows for key in ids):
            continue
        left, right = map(hits, ids)
        shared = left & right
        lines.append(
            f"| {name} | {len(shared)} | {len(shared - base)} | {len(base - shared)} | {len(shared & teacher)} | {len(teacher - shared)} |"
        )
    if not lines:
        return []
    return [
        "",
        "### Which successes survive both training runs?",
        "",
        "Both seeds must solve both starting points under both phrasings. Shared gains count new successes relative to the starting student. A failure in either seed counts as a loss. These runs use identical maps, so they test sensitivity to training variation. The 120B reference has a strict one-token limit.",
        "",
        f"| Updates | Shared / {len(rows['base'][1])} | Shared gains | Parent losses | Teacher retained / {len(teacher)} | Teacher missed |",
        "|---|---:|---:|---:|---:|---:|",
        *lines,
    ]


def results():
    notes = [
        "## Moving the routing skill into one pass",
        "",
        "Each pair uses the same graph across both phrasings. The starting point changes within a pair. Both versions must be right on both starts for a stable success. All students use 26 visits with one output token. No layers are removed. See the [intervention design](LOOP.md).",
        "",
    ]
    if (ROOT / "groups.json").is_file():
        selected = read(ROOT / "groups.json")
        blocks = ", ".join(map(str, selected["top"]))
        notes += [
            f"Seed 1917 selected blocks {blocks} in order of the measured effect. The same six locations are fixed for both seeds. Each cell below averages the loss in destination logit margin after individually reverting the query and value outputs in one of those blocks. Positive values mean the learned changes helped on these prompts.",
            "",
            "| Scan | Selected six | Weakest six | Random six | Repeated six | Largest six |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        ranks = []
        reference = read(ROOT / "1917/localize.json")["damage"]
        for seed in SEEDS:
            for split in ("localize", "recheck"):
                path = ROOT / str(seed) / f"{split}.json"
                if not path.exists():
                    continue
                scan = read(path)
                if scan["digest"] != digest(puzzles(split)):
                    raise ValueError("Wrong calibration prompts")
                values = [
                    mean(scan["damage"][i] for i in selected[name])
                    for name in ("top", "weak", "random", "recurrent", "norm")
                ]
                title = "First set" if split == "localize" else "Replication"
                damage = scan["damage"]
                order = sorted(range(len(damage)), key=lambda i: -damage[i])[:6]
                overlap = len(set(order).intersection(selected["top"]))
                stability = correlation(reference, damage, method="ranked")
                magnitude = correlation(scan["norms"], damage, method="ranked")
                ranks.append(
                    f"| {title} · {seed} | {', '.join(map(str, order))} | {overlap} | {stability:.2f} | {magnitude:.2f} |"
                )
                notes.append(
                    f"| {title} · {seed} | "
                    + " | ".join(f"{v:.3f}" for v in values)
                    + " |"
                )
        notes += [
            "",
            "### Do the same blocks matter on a new scan?",
            "",
            "These rankings are descriptive. The weight edits use the original selection throughout. Overlap counts the original six blocks recovered. Spearman correlations compare the effect ranking across all 26 blocks with the first scan and with each run’s own weight update magnitudes.",
            "",
            "| Scan | Six largest effects | Overlap | First scan | Update size |",
            "|---|---|---:|---:|---:|",
            *ranks,
            "",
        ]
    questions = {split: puzzles(split) for split in SPLITS}
    rows = {}
    for key, label, folder in sources():
        teacher = key == "teacher"
        if not (
            folder / ("route_changed.json" if teacher else "results.json")
        ).is_file():
            continue
        if not teacher:
            verified = read(folder / "results.json")
            if (
                verified["source"]
                != read(
                    LAB
                    / (folder.name if key.endswith("/plain") else SOURCE)
                    / "export.json"
                )["digest"]
            ):
                raise ValueError("Mismatched student")
            if "blocks" in verified and verified["blocks"] != selected[folder.name]:
                raise ValueError("Changed group")
        stable, counts, parts = routes(folder, questions)
        rows[key] = (label, stable, counts, folder)
    if not rows:
        return notes + [
            "The new comparison is in progress. Results appear after each completed check.",
            "",
        ]
    notes += [
        "All scores are out of 320 pairs except six moves, which is out of 64. Missed counts stable teacher successes lost by the student.",
        "",
        "| Model | Original wording | Changed wording | Stable | Six moves stable | Missed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    guards = []
    for key, (label, stable, counts, folder) in rows.items():
        missed = (
            sum(v and not stable[k] for k, v in rows["teacher"][1].items())
            if "teacher" in rows
            else "—"
        )
        notes.append(
            "| " + label + " | " + " | ".join(map(str, [*counts, missed])) + " |"
        )
        if key == "teacher":
            continue
        prev = scores(read(folder / "previous.json"), sets()["dev"])
        archive = read(folder / "decisions.json")
        if archive["digest"] != digest([asdict(c) for c in cases("dev")]):
            raise ValueError("Changed archive")
        grounded = {r["uid"]: r["grounded"] for r in archive["rows"]}
        if key == "base":
            prior, original = prev, grounded
        if "base" in rows:
            lost = sum(v and not prev[k] for k, v in prior.items())
            dropped = sum(v and not grounded[k] for k, v in original.items())
            guards.append(
                f"| {label} | {sum(prev.values())} | {lost} | {sum(grounded.values())} | {dropped} |"
            )
    changes = []
    for seed in SEEDS:
        for arm in ("all", "plain", "random", "recurrent", "norm", "weak"):
            a, b = f"{seed}/{arm}", f"{seed}/top"
            if a in rows and b in rows:
                changes.append(
                    transitions(
                        rows[a][1], rows[b][1], parts, rows[a][0] + " to selected six"
                    )
                )
    if changes:
        notes += [
            "",
            "Changes count whole stable pairs, resampled within distance for 5,000 bootstrap draws. Comparisons are exploratory.",
            "",
            "| Change | Gained | Lost | Net pp | 95% interval, pp |",
            "|---|---:|---:|---:|---:|",
            *changes,
        ]
    if guards:
        notes += [
            "",
            "Every loss counts an earlier success of the starting student, regardless of gains on other examples.",
            "",
            "| Model | Reasoning / 283 | Lost | Archive / 120 | Lost |",
            "|---|---:|---:|---:|---:|",
            *guards,
        ]
    return notes + repeatability(rows) + [""]
