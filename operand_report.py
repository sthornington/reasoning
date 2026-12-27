"""Report aggregate transfer, interventions and costs after the local checks pass."""

import math
import random
from statistics import mean

from infer import path_for
from operand_fit import recipe
from operand_probe import identities
from operands import (
    BUDGET,
    ROOT,
    TESTS,
    metrics,
    model,
    models,
    protocol,
    questions,
    source,
)
from skills_probe import LAB
from subtraction import ROOT as SUB
from subtraction_report import hiking_families
from teacher_report import transitions
from width_study import ROOT as WIDTH
from width_study import SEEDS, read


def available():
    yield "teacher", "120B teacher", None
    for seed in SEEDS:
        for name, title in models(seed):
            yield name, f"{title} · {seed}", seed


def check(name, seed):
    identity = (
        path_for("teacher").name
        if seed is None
        else read(LAB / name / "export.json")["digest"]
    )
    if read(ROOT / name / "complete.json") != {
        "identity": identity,
        "budget": BUDGET,
        "tests": [protocol(k) for k in TESTS],
    }:
        raise ValueError("Incorrect evaluation identity")
    if name.startswith("operand_"):
        if read(LAB / name / "operand.json") != recipe(seed, name.split("_")[-1]):
            raise ValueError("Mismatched edit")
        if read(LAB / name / "replicate.json")["digest"] != identity:
            raise ValueError("Replica identity changed")


def guidance():
    path = ROOT / "teacher/fit.json"
    if not path.exists():
        return ["Teacher digit distributions are pending.", ""]
    data = read(path)
    if (
        data["protocol"] != protocol("fit")
        or data["teacher"] != path_for("teacher").name
    ):
        raise ValueError("Different training reference")
    totals = []
    for pos, title in enumerate(("Tens", "Units with correct tens digit supplied")):
        rows = []
        for q, r in zip(questions("fit"), data["rows"], strict=True):
            if q.uid != r["uid"]:
                raise ValueError("Teacher target mismatch")
            vals = r["scores"][pos]
            correct = int(q.answer[pos])
            mass = sum(map(math.exp, vals))
            if len(vals) != 10 or not 0 < mass <= 1.005:
                raise ValueError("Invalid distribution")
            rows.append(
                (
                    correct == max(range(10), key=lambda j: vals[j]),
                    mass,
                    math.exp(vals[correct]) / mass,
                )
            )
        a, b, c = zip(*rows, strict=True)
        totals.append(
            f"| {title} | {sum(a)} / {len(rows)} | {mean(b):.2%} | {mean(c):.2%} |"
        )
    return [
        "These training diagnostics restrict the choice to ten digits. Mass is the probability of those ten tokens together. Share is the probability of the correct digit after normalizing over the ten. The units prompt supplies the correct first digit. All free evaluations withhold both digits.",
        "",
        "| Position | Top digit correct | Mass | Correct share |",
        "|---|---:|---:|---:|",
        *totals,
        "",
    ]


def interval(xs):
    if len(xs) != 32:
        raise ValueError("Incomplete replication")
    rng = random.Random(700301)
    samples = sorted(sum(rng.choices(xs, k=32)) / 32 for _ in range(2000))
    return f"{mean(xs):+.2f} ({samples[50]:+.2f} to {samples[-51]:+.2f})"


def mapping():
    rows = []
    for seed in SEEDS:
        path = ROOT / str(seed) / "scan.json"
        if not path.exists():
            continue
        scan = read(path)
        if any(scan[k] != v for k, v in identities(seed).items()):
            raise ValueError("Mapping sources changed")
        for key, title in [
            ("soft", "Selected"),
            ("late", "Late"),
            ("random", "Random"),
            ("weak", "Lowest"),
        ]:
            group = scan["groups"][key]
            weak, use, ignore, both = zip(*group["insert"], strict=True)
            removed = [r[0] for r in group["remove"]]
            sites = ", ".join(map(str, scan["selected"][key]))
            rows.append(
                f"| {title} · {seed} | {sites} | {interval(weak)} | {interval(removed)} | {mean(use):+.2f} | {mean(ignore):+.2f} | {mean(both):+.2f} |"
            )
    if not rows:
        return ["The activation scan and its rollback checks are pending.", ""]
    return [
        "Insertion gives the change in the worst answer’s log probability after substituting all six parent blocks into the student. Removal gives the loss from the reverse exchange. The final columns show mean changes after insertion across each type of instruction. Values are in natural log units. Intervals resample the 32 replication families 2,000 times.",
        "",
        "| Group | Blocks | Insertion (95%) | Removal (95%) | Use | Ignore | Both |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def study(tag, completed):
    from width_report import lost

    rows = []
    outcomes = {}
    for name, title, _ in completed:
        record = read(ROOT / name / (tag + ".json"))
        values, short = metrics(tag, record)
        outcomes[name] = values
        stats = [
            sum(values[k].values()) for k in ("use", "ignore", "one", "both", "all")
        ]
        miss = (
            [lost(outcomes["teacher"][k], values[k]) for k in ("one", "both", "all")]
            if "teacher" in outcomes and name != "teacher"
            else ["–"] * 3
        )
        cut = sum(not r["done"] for r in record["rows"])
        rows.append(
            f"| {title} | " + " | ".join(map(str, [*stats, *miss, short, cut])) + " |"
        )
    if not rows:
        return []
    comparisons = []
    for seed in SEEDS:
        ref = model(seed, "soft")
        if ref not in outcomes:
            continue
        for name, title in models(seed):
            if name not in outcomes or name == ref:
                continue
            for measure in ("both", "all"):
                a, b = outcomes[name][measure], outcomes[ref][measure]
                comparisons.append(
                    transitions(
                        a,
                        b,
                        {"families": list(a)},
                        f"{measure.title()} vs {title} · {seed}",
                    )
                )
    heading = (
        "A museum lends paintings"
        if tag == "test"
        else "A purchase stated before the prices"
    )
    result = [
        f"### {heading}",
        "",
        "| Model | Use | Ignore | One | Both | All | Miss one | Miss both | Miss all | Shortcut | Cut off |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if comparisons:
        result += [
            "Gains and losses compare the mapped, teacher-trained edit with each listed model. The paired intervals resample whole families. Overlap with zero gives no evidence of equivalence.",
            "",
            "| Comparison | Gained | Lost | Net points | 95% interval |",
            "|---|---:|---:|---:|---:|",
            *comparisons,
            "",
        ]
    return result


def costs(completed):
    from loop_tasks import puzzles
    from teacher_report import paired_questions, scores
    from training_sets import sets
    from width_report import grounded, lost

    rows = []
    for seed in SEEDS:
        reference = None
        for name, title, s in completed:
            if s != seed or not (name == source(seed) or name.startswith("operand_")):
                continue
            path = WIDTH / name
            record = read(path / "screen.json")
            if record["digest"] != read(ROOT / name / "complete.json")["identity"]:
                raise ValueError("Wrong retention checks")
            qs = puzzles("fresh")
            routes = read(path / "fresh.json")
            hits = [
                hiking_families(
                    SUB / name if name == source(seed) else ROOT / name,
                    "" if name == source(seed) else "hike-",
                )[0],
                scores(read(path / "previous.json"), sets()["dev"]),
                grounded(path / "decisions.json", "dev"),
                paired_questions(qs, scores(routes, qs))[0],
            ]
            if name == source(seed):
                reference = hits
            if reference is None:
                raise ValueError("Missing source checks")
            stats = " | ".join(
                f"{sum(x.values())} | {lost(y, x)}"
                for x, y in zip(hits, reference, strict=True)
            )
            rows.append(
                f"| {title} | {stats} | {record['parameters'] / 1e9:.3f} | {record['bytes'] / 1e9:.3f} | {routes['peak_gib']:.2f} | {routes['single_ms']:.1f} |"
            )
    if not rows:
        return []
    return [
        "## Which earlier successes were lost?",
        "",
        "These checks reuse development items. Every lost count is relative to the original 2.45B Conditional export. Memory is peak allocated GPU memory during routing. Latency is median single-token routing time.",
        "",
        "| Model | Hiking / 192 | Lost | Reason / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost | Params B | GB | GiB | ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def results():
    completed = []
    for name, title, seed in available():
        if (ROOT / name / "complete.json").exists():
            check(name, seed)
            completed.append((name, title, seed))
    doc = [
        "# Can the student tell which quantities matter?",
        "",
        "An earlier [six-block transfer](reports/width.md) strengthened the signal for a correct tens digit but recovered only 13 of 192 arithmetic families, compared with 77 for the donor. This test asks whether a model can use two amounts together and ignore either one when the instruction changes.",
        "",
        "## Free responses",
        "",
        "Each setting has 48 new families. In each family the quantities stay fixed across three instructions. Use the first amount, use the second, or use both. One amount then changes by one or ten. The model answers each of the six questions separately, with a 12-token limit and no tools. All six must pass to score the family.",
        "",
        "Use and Ignore require both answers right when the changed amount is relevant or irrelevant to a one-amount instruction. One requires all four such answers. Both requires both answers to the two-amount instruction. Miss counts successes of the 120B teacher lost by each student. Shortcut counts answers equal to a single subtraction among 96 questions requiring two. Cut off counts unfinished responses out of 288.",
        "",
    ]
    if not completed:
        doc += ["No full free-response evaluation has finished yet.", ""]
    for tag in TESTS:
        doc += study(tag, completed)
    doc += costs(completed)
    doc += [
        "## Where does the compressed model lose the computation?",
        "",
        "We substitute one feed-forward output at a time from the 3.22B parent into the 2.45B Conditional model. Each answer is scored by the log probability of generating its two digits after a space, with the first digit given when scoring the second. We take the lowest of the six scores per family. On 16 discovery families we select the six blocks that improve the average of these minima most. The first seed fixes the sites for both seeds.",
        "",
        "We check joint effects on 32 different families and require a temporary physical weight exchange to reproduce the measured activation substitution. We verify that both complete networks return to their original fingerprints. The larger feed-forward modules are used only during this test.",
        "",
        *mapping(),
        "## What can the 120B teacher teach at those sites?",
        "",
        "Each run starts from the same smaller model and fits rank-eight changes to six feed-forward output projections on 384 training prompts, then merges them. These are 393,216 trainable parameters. Each exported model must match the original parameter count and file size. We check the source after undoing the merge. The reloaded export must reproduce the merged model’s replication scores before free evaluation.",
        "",
        "Every run uses the same exact response loss. An additional loss matches digit probabilities at temperature two, weighted by one quarter after scaling by temperature squared. The selected blocks receive the teacher’s probabilities, the same probabilities shuffled among examples with the same correct digit at that position, or exact digit targets. Late and random controls receive the teacher’s probabilities at six other chosen blocks. The comparison with shuffled targets tests whether the individual teacher predictions help. All intervals are exploratory.",
        "",
        *guidance(),
    ]
    return "\n".join(doc).rstrip() + "\n"
