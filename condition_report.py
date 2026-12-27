"""Aggregate the paired report-applicability test without publishing prompts."""

from random import Random
from statistics import mean

from condition_edit import recipe, supervision
from condition_map import meta
from condition_study import ARMS, MODES, ROOT, SIZE, check, edited, file, panel, source
from infer import path_for
from skills_probe import LAB
from width_study import SEEDS, read


def interval(values):
    rng = Random(9114)
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return f"{samples[49]:+.2f} to {samples[1949]:+.2f}"


def score(rows):
    examples = panel("test")
    solved = set()
    totals = {k: 0 for k in ("seek", "spent", "read", "closed")}
    cuts = claims = 0
    for q, r in zip(examples, rows, strict=True):
        if q.uid != r["uid"]:
            raise ValueError("Reordered results")
        if not r["done"]:
            cuts += 1
        elif r["text"].strip() == q.gold:
            solved.add(q.uid)
            totals[q.role] += 1
        elif q.role in ("seek", "spent") and r["text"].split()[:1] in (["A"], ["B"]):
            claims += 1
    projects = {
        j // SIZE
        for j in range(0, len(examples), SIZE)
        if all(q.uid in solved for q in examples[j : j + SIZE])
    }
    return totals, claims, cuts, solved, projects


def measurements():
    rows = []
    for seed in SEEDS:
        scan = ROOT / str(seed) / "scan.json"
        if not scan.exists():
            continue
        results = read(scan)
        if results["meta"] != meta(seed):
            raise ValueError("Stale condition map")
        for k, v in results["arms"].items():
            changed = list(map(mean, v["change"]))
            zero, one = map(mean, zip(*v["change"], strict=True))
            rows.append(
                f"| {seed} · {k} | {v['prediction']:+.2f} | {zero:+.2f} | {one:+.2f} | {mean(changed):+.2f} | {interval(changed)} | {sum(x > 0 for x in changed)} |"
            )
    return rows


def students():
    for seed in SEEDS:
        yield seed, source(seed), f"Starting student · {seed}"
        for arm, title in ARMS.items():
            yield seed, edited(seed, arm), f"{title} · {seed}"


def outcomes():
    rows = []
    teacher = None
    baselines = {}
    for seed, name, title in [(None, "teacher", "120B"), *students()]:
        for mode in MODES:
            path = file(name, "test", mode)
            if not path.exists():
                continue
            identity = (
                path_for(name).name
                if name == "teacher"
                else read(LAB / name / "export.json")["digest"]
            )
            if seed and name != source(seed):
                arm = name.split("_")[-1].removeprefix("match")
                validate(name, seed, arm, identity)
            result = check(read(path), "test", mode, identity)
            counts, claims, cuts, items, projects = score(result["rows"])
            if seed and name == source(seed):
                baselines[seed, mode] = items
            if name == "teacher" and mode == "deliberating":
                teacher = (items, projects)
            rows.append((seed, title, mode, counts, claims, cuts, items, projects))
    out = []
    for seed, title, mode, counts, claims, cuts, items, projects in rows:
        missing = ["–", "–"]
        if teacher and seed:
            missing = [len(teacher[0] - items), len(teacher[1] - projects)]
        delta = ["–", "–"]
        if (seed, mode) in baselines:
            base = baselines[seed, mode]
            delta = [len(items - base), len(base - items)]
        data = [
            *counts.values(),
            claims,
            cuts,
            len(items),
            len(projects),
            *missing,
            *delta,
        ]
        out.append(f"| {title} · {mode} | " + " | ".join(map(str, data)) + " |")
    return out


def validate(name, seed, arm, identity):
    if (
        read(LAB / name / "condition.json") != recipe(seed, arm)
        or read(LAB / name / "validation.json")["model"] != identity
    ):
        raise ValueError("Changed condition edit")


def results():
    rows = measurements()
    if not rows:
        return []
    out = [
        "## Does this report apply?",
        "",
        "We change the requested period and the report period independently, holding all numbers and the project fixed. Then we reverse the winner and vary the call budget. The 2.63B starting student was trained on verified answers. The tests below use new projects and vocabulary, with separate sets for discovery, replication, training and evaluation.",
        "",
        "The score is the log odds of choosing A or B over requesting evidence or abstaining. We subtract the average for mismatched periods from the average for matching periods. This cancels a fixed preference for any one period or for always acting.",
        "",
        "We select 32 attention heads in eight layers on 12 projects and scale their outputs up or down by 20%. Predicted is the linear estimate on discovery cases. The remaining columns measure the actual change on 16 other projects. The 95% intervals resample whole projects 2,000 times. Plus counts projects where the contrast rose. A contrast can improve even if the model starts rejecting valid evidence.",
        "",
        "| Seed and sites | Predicted | No call | One call | Mean | 95% interval | Plus / 16 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "### Do saved weight edits change decisions?",
        "",
        "Mapped and random gains rescale the corresponding columns of the attention output projections. Separate rank-eight edits learn the teacher’s first action on 256 training prompts using its direct or deliberating answers. Random heads receive the same deliberating labels. Answer keys provide a control. The fits share the prompts for which both teacher modes returned an action. We verify the original weights after rollback and repeat the measurement after loading each saved model. These edits preserve file size.",
        "",
    ]
    if all(file("teacher", "fit", m).exists() for m in MODES):
        targets = supervision()
        pairs = [
            (a, b, c)
            for a, b, c in zip(
                *(targets[k] for k in ("direct", "mentor", "oracle")), strict=True
            )
            if c >= 0
        ]
        out.extend(
            [
                f"On the {len(pairs)} common training prompts, direct and deliberating actions differ {sum(a != b for a, b, c in pairs)} times. Direct agrees with the answer key {sum(a == c for a, b, c in pairs)} times and deliberating agrees {sum(b == c for a, b, c in pairs)} times. Identical targets cannot distinguish a teacher effect from a key effect.",
                "",
            ]
        )
    actual = outcomes()
    if actual:
        out.extend(
            [
                "Each action column is out of 96. Fetch and Abstain require rejecting the report. Read and Closed require the right winner and citation with one or zero calls left. Claims count unsupported choices. All requires 16 correct responses on a project. Miss and Miss all count individual and complete project successes lost against the deliberating teacher. Gains and losses use the starting student in the same mode. Direct uses 16 tokens and deliberating uses 768. Results are simulated decisions with no live tool calls.",
                "",
                "| Model and mode | Fetch | Abstain | Read | Closed | Claims | Cut | Exact / 384 | All / 24 | Miss | Miss all | Gained | Lost |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *actual,
                "",
            ]
        )
    return out
