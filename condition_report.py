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


def winner_pairs(split, rows):
    # Each group has 2 call budgets x 2 values x 2 requested x 2 observed periods.
    qs = panel(split)
    solved = set()
    repeated = [0, 0]
    stable = 0
    choices = 0
    matched = 0
    for j, (q, r) in enumerate(zip(qs, rows, strict=True)):
        if q.uid != r["uid"]:
            raise ValueError("Out of order condition pair")
        if (j // 4) % 2:
            continue
        other = qs[j + 4]
        if (
            q.role != other.role
            or q.uid[:-3] != other.uid[:-3]
            or q.uid[-2:] != other.uid[-2:]
        ):
            raise ValueError("Different comparison contexts")
        answers = [t["text"].strip() if t["done"] else "" for t in (r, rows[j + 4])]
        exact = answers == [q.gold, other.gold]
        if q.role in ("read", "closed"):
            if {q.gold[0], other.gold[0]} != {"A", "B"}:
                raise ValueError("No change of winner")
            matched += 1
            if exact:
                solved.add(q.uid)
            actions = [t.split()[:1] for t in answers]
            choices += actions.count(["A"])
            for i, a in enumerate("AB"):
                repeated[i] += actions == [[a], [a]]
        else:
            if q.gold != other.gold:
                raise ValueError("Bad invariant pair")
            stable += exact
    if matched * 4 != len(qs):
        raise ValueError("Unbalanced winner comparison")
    return solved, [matched, len(solved), *repeated, choices, stable]


def reversals():
    from compact_transfer import models, verify
    from followups import row

    rows = []
    refs = {}
    candidates = [
        ("teacher", "120B"),
        *((name, title) for _, name, title in students()),
        *(pair for seed in SEEDS for pair in models(seed).items()),
    ]
    for name, title in candidates:
        for split in ("fit", "test") if name == "teacher" else ("test",):
            for mode in MODES:
                p = file(name, split, mode)
                if not p.exists():
                    continue
                if name == "teacher":
                    identity = path_for(name).name
                elif name.startswith("compact_"):
                    identity = verify(name)
                else:
                    identity = read(LAB / name / "export.json")["digest"]
                d = check(read(p), split, mode, identity)
                hit, counts = winner_pairs(split, d["rows"])
                lost = unique = "–"
                if name == "teacher" and split == "test":
                    refs[mode] = hit
                elif name != "teacher" and mode in refs:
                    lost = len(refs[mode] - hit)
                    unique = len(hit - refs[mode])
                rows.append(row(title, mode, split, *counts, lost, unique))
    if not rows:
        return []
    return [
        "### Does changing one measurement reverse the decision?",
        "",
        "On applicable reports the winning item flips when one digit changes. Reversed requires two correct winners with the right report number. A twice and B twice count repeated first actions. A choices counts individual A actions out of twice the number of pairs. A separate equal number of inapplicable report pairs require the same lookup or abstention both times. Stable counts exact successes there. Lost and Student only compare reversals against the teacher in the same mode. Pairs share projects and are not independent.",
        "",
        "Training reports list A first and hold out different periods, projects and wording for testing. Test reports list B first. The split difference cannot identify which change matters. These are diagnostic results on a development set.",
        "",
        "| Model | Mode | Split | Pairs | Reversed | A twice | B twice | A choices | Stable | Lost | Student only |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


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


def preservation():
    from evidence_policy import ROOT as policies
    from evidence_policy import TESTS, rollup
    from loop_tasks import puzzles
    from subtraction_report import hiking_families
    from teacher_report import paired_questions, scores
    from training_sets import sets
    from width_report import grounded
    from width_study import ROOT as width

    def solved(name):
        original = []
        for tag in TESTS:
            rows = read(policies / name / f"{tag}.json")["rows"]
            original.append(rollup(tag, rows)["all"])
        qs = puzzles("fresh")
        return [
            {k for k, v in d.items() if v}
            for d in (
                *original,
                hiking_families(policies / name, "hike-")[0],
                scores(read(width / name / "previous.json"), sets()["dev"]),
                grounded(width / name / "decisions.json", "dev"),
                paired_questions(qs, scores(read(width / name / "fresh.json"), qs))[0],
            )
        ]

    baselines = {}
    lines = []
    for seed, name, title in students():
        if not (policies / name / "complete.json").exists():
            continue
        actual = solved(name)
        if name == source(seed):
            baselines[seed] = actual
            cells = [str(len(a)) for a in actual]
        else:
            cells = [
                f"{len(a - b)} / {len(b - a)}"
                for a, b in zip(actual, baselines[seed], strict=True)
            ]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    if not lines:
        return []
    return [
        "### What did the edit cost the reader?",
        "",
        "The starting row gives absolute scores for the verified-answer student. Each other row counts gains / losses relative to that same checkpoint. The first two tests each require twelve correct decisions per project. The remaining four reuse development tasks. No gain cancels a loss in a different skill.",
        "",
        "| Model | New wording / 48 | Reordered / 48 | Hiking / 192 | Reason / 283 | Archive / 120 | Routes / 320 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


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
        "The first mapped and random gains rescale the corresponding columns of the attention output projections by 20% in the selected directions. The 5% follow-up was motivated by losses on the initial test and reuses those examples.",
        "",
        "The lookup transplant moves the difference learned at 32 heads from a 2.45B student into the 2.63B reader. All 26 unedited output matrices must match exactly. The donor trained on fictional two-step searches. Its control trained on the same examples at random heads in the same layers. The combined versions add the learned difference to the reader after its 20% change, including overlapping columns. These edits use no further training.",
        "",
        "Separate rank-eight edits learn the teacher’s first action on 256 training prompts using its direct or deliberating answers. Random heads receive the same deliberating labels. Answer keys provide a control. The fits share the prompts for which both teacher modes returned an action. We verify the original weights after rollback and repeat the measurement after loading each saved model. These edits preserve file size.",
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
        projects = {
            i // SIZE
            for i, (a, b) in enumerate(
                zip(targets["direct"], targets["mentor"], strict=True)
            )
            if a != b
        }
        out.extend(
            [
                f"On the {len(pairs)} common training prompts, direct and deliberating actions differ {sum(a != b for a, b, c in pairs)} times across {len(projects)} of {len(panel('fit')) // SIZE} projects. Deliberation brought {sum(a != c == b for a, b, c in pairs)} gains and {sum(a == c != b for a, b, c in pairs)} losses against the key. Direct agrees with the answer key {sum(a == c for a, b, c in pairs)} times and deliberating agrees {sum(b == c for a, b, c in pairs)} times. Identical targets cannot distinguish a teacher effect from a key effect.",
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
    return out + reversals() + preservation()
