"""Publish aggregate controls for order-sensitive decisions and weight interventions."""

from statistics import mean

from compact_transfer import PATH_EDITS, model
from condition_report import interval
from condition_study import check, file, panel
from eligibility import ROOT, identity, record, students
from eligibility_path import checked, location
from followups import row
from width_study import SEEDS, read


def screening(seed):
    rows = []
    for name, title in students(seed).items():
        if not file(name, "test", "direct").is_file():
            continue
        runs = check(
            read(file(name, "test", "direct")), "test", "direct", identity(name)
        )
        totals = []
        for first in ("Project", "Report"):
            pairs = [
                (q, r["text"].strip() if r["done"] else "")
                for q, r in zip(panel("test"), runs["rows"], strict=True)
                if q.user.startswith(first)
            ]
            invalid = [(q, t) for q, t in pairs if q.role in ("spent", "seek")]
            if len(pairs) != 192 or len(invalid) != 96:
                raise ValueError("Unbalanced development panel")
            totals.extend(
                [
                    sum(q.gold == t for q, t in pairs),
                    sum(t.split()[:1] in (["A"], ["B"]) for q, t in invalid),
                ]
            )
        rows.append(row(title, *totals))
    if not rows:
        return []
    return [
        f"### Earlier wording comparison for seed {seed}",
        "",
        "These development prompts put the question first on twelve projects and the report first on another twelve. Exact counts complete commands out of 192. Unsupported counts selecting a winner when the report did not apply, out of 96. Projects and wording also changed, so this comparison alone cannot isolate an order effect.",
        "",
        "| Model | Question first exact | Unsupported | Report first exact | Unsupported |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def gaps(panel):
    return [
        [valid - invalid for order in project for invalid, valid, *_ in order]
        for project in panel
    ]


def difference(left, right):
    return [
        [x - y for x, y in zip(a, b, strict=True)]
        for a, b in zip(gaps(left), gaps(right), strict=True)
    ]


def winner_table(d, names):
    def paired_changes(first, second):
        return [
            [
                mean(a[o][b][c] - z[o][b][c] for o in range(2) for b in range(2))
                for c in (2, 3)
            ]
            for a, z in zip(first, second, strict=True)
        ]

    rows = []
    random = d["groups"]["pathrandom"]["forward"]
    for name, title in names.items():
        trial = d["groups"][name]
        forward = paired_changes(trial["forward"], d["before"])
        reverse = paired_changes(trial["reverse"], d["wide"])
        vs = [mean(v) for v in paired_changes(trial["forward"], random)]
        a, b = map(mean, zip(*forward, strict=True))
        rows.append(
            row(
                title,
                f"{a:+.2f}",
                f"{b:+.2f}",
                f"{(a + b) / 2:+.2f}",
                f"{(a - b) / 2:+.2f}",
                sum(min(v) > 0 for v in forward),
                f"{mean(map(mean, reverse)):+.2f}",
                f"{mean(vs):+.2f}" if name != "pathrandom" else "–",
                interval(vs) if name != "pathrandom" else "–",
            )
        )
    return [
        "The same swaps also test which item wins, after the block selection has been locked. On applicable reports, A and B show the change in the correct letter’s logit margin when each wins. Sensitivity averages the two, canceling constant letter preferences. Bias is half their difference. Both counts projects where the two margins improve on average over order and budget. Reverse measures sensitivity when moving blocks the opposite way. These margins do not score free decisions or citations.",
        "",
        "| Group | A | B | Sensitivity | Bias toward A | Both /24 | Reverse | Over random | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        *rows,
        "",
    ]


def path_table(d, seed):
    names = {**PATH_EDITS, "initial": "Initial selection", "all": "All eligible"}
    observed, predicted = map(gaps, (d["observed"], d["predicted"]))
    mae = mean(
        abs(x - y)
        for a, b in zip(observed, predicted, strict=True)
        for x, y in zip(a, b, strict=True)
    )

    def avg(x):
        return mean(map(mean, x))

    nominal = d["groups"]["pathrandom"]["forward"]
    rows = []
    for k, label in names.items():
        forward = d["groups"][k]["forward"]
        reverse = d["groups"][k]["reverse"]
        delta = difference(forward, d["before"])
        backwards = difference(reverse, d["wide"])
        vs = list(map(mean, difference(forward, nominal)))
        key = ", ".join(map(str, d["arms"][k])) if k != "all" else "20 blocks"
        polarity = [
            mean(
                p[o][b][i] - ref[o][b][i]
                for p, ref in zip(forward, d["before"], strict=True)
                for o in range(2)
                for b in range(2)
            )
            for i in range(2)
        ]
        rows.append(
            row(
                label,
                key,
                *(f"{mean(col):+.2f}" for col in zip(*delta, strict=True)),
                *(f"{v:+.2f}" for v in (*polarity, avg(delta), avg(backwards))),
                sum(min(v) > 0 for v in delta),
                f"{mean(vs):+.2f}" if k != "pathrandom" else "–",
                interval(vs) if k != "pathrandom" else "–",
            )
        )
    layers = []
    for i in d["meta"]["eligible"]:
        positions = d["scores"][i]
        effects = list(map(sum, positions))
        layers.append(
            row(
                i,
                *(f"{x:+.2f}" for x in effects),
                f"{min(effects):+.2f}",
                *(f"{mean(col):+.2f}" for col in zip(*positions, strict=True)),
                ", ".join(label for k, label in PATH_EDITS.items() if i in d["arms"][k])
                or "–",
            )
        )
    return [
        f"### What changed when the blocks moved together for seed {seed}?",
        "",
        f"Across twelve discovery projects, the integrated gradient predicted a mean gap change of {avg(predicted):+.2f}. Replacing all 20 eligible blocks together gave {avg(observed):+.2f}. Mean absolute prediction error was {mae:.2f} across 48 project, order and call combinations. A large error weakens the interpretation of individual contributions.",
        "",
        "On 24 other projects, Q and R mean question or report first. The digit gives the calls left. The four columns show the change in separation. Mismatch and Match give the underlying shifts toward choosing an answer. Positive shifts on mismatched evidence favor unsupported claims. Forward averages the four separation changes. Reverse moves the smaller blocks into the original reader. Consistent requires progress in all four cells for one project. The last two columns compare forward changes with a single fixed random group and resample whole projects 2,000 times.",
        "",
        "| Group | Layers | Q0 | Q1 | R0 | R1 | Mismatch | Match | Forward | Reverse | Consistent | Over random | 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *rows,
        "",
        *winner_table(d, names),
        "The discovery contributions below are estimates along a joint change in all eligible blocks. Earlier and Last separate prompt positions and average across the four cells. The six wider blocks stay fixed. Layer numbers start at zero.",
        "",
        "| Layer | Q0 | Q1 | R0 | R1 | Minimum | Earlier | Last | Selection |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *layers,
        "",
    ]


def audit_table():
    rows = []
    available = {
        name: record(name)
        for name in ("teacher", *(n for s in SEEDS for n in students(s)))
        if (ROOT / name / "audit.json").exists()
    }
    if not available:
        return []
    for seed in SEEDS:
        base = available.get(model(seed, "joint"))
        names = students(seed)
        if seed == SEEDS[0]:
            names = {"teacher": "120B direct", **names}
        for name, label in names.items():
            if name not in available:
                continue
            hits, pairs, projects, claims, cuts = available[name]
            lost = ["–"] * 3
            if "teacher" in available and name != "teacher":
                lost = [
                    len(a - b)
                    for a, b in zip(
                        available["teacher"][:3], (hits, pairs, projects), strict=True
                    )
                ]
            delta = ["–", "–"]
            if base and name != "teacher":
                delta = [len(hits - base[0]), len(base[0] - hits)]
            rows.append(
                row(
                    label,
                    len(hits),
                    len(pairs),
                    len(projects),
                    *claims,
                    cuts,
                    *delta,
                    *lost,
                )
            )
    return [
        "### Do saved edits survive a change of order?",
        "",
        "This offline test uses 24 additional projects, new conditions, different wording and the opposite order of the numerical options. Each model gets 16 tokens per command. Both orders requires two complete commands on the same evidence. A project requires all 32 responses. Q and R count unsupported answers with question or report first, out of 192 each. Gains and losses compare to the unedited 2.45B transplant for that seed. The last three columns count the direct teacher’s successes lost by each model.",
        "",
        "| Model | Exact / 768 | Both orders / 384 | Projects / 24 | Q unsupported | R unsupported | Cut | Gained | Lost | Missed | Missed pairs | Missed projects |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def results():
    from measurement_order import results as presentation

    out = [
        "## Does the order of the question and report matter?",
        "",
        "The original block scan was nearly saturated. We now compare the log odds of selecting an answer over seeking evidence or abstaining. The separation is that score on matching reports minus the score on mismatched ones. For each project we cross both requested conditions, both reported conditions, two winners, two call budgets and both orders. Moving the report changes only the order. Each other switch changes one token in the local model.",
        "",
        "We gradually replace the outputs of 20 equal-width feed-forward blocks with the corresponding reader outputs. At four points along this path we differentiate the score through both branches. We rank each block by its weakest estimated contribution across both orders and budgets. We freeze four sites, four low-sensitivity sites and a random group for replication. The exported edits keep the same size. The decision test requires unrestricted commands and a correct argument whenever applicable.",
        "",
    ]
    for seed in SEEDS:
        out += screening(seed)
        if location(seed).is_file():
            out += path_table(checked(seed), seed)
    return out + presentation() + audit_table()
