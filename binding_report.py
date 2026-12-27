"""Publish only aggregate outcomes and paired losses from head interventions."""

import random
from statistics import mean

from binding import ROOT, TESTS, TITLES, models, summarize
from binding_edit import plan
from binding_eval import metadata
from binding_probe import identities
from infer import path_for
from operands import source
from skills_probe import LAB
from teacher_report import transitions
from width_study import ROOT as WIDTH
from width_study import SEEDS, read


def completed():
    if (ROOT / "teacher/complete.json").exists():
        if read(ROOT / "teacher/complete.json") != metadata(path_for("teacher").name):
            raise RuntimeError("Teacher changed")
        yield "teacher", "120B teacher", None
    for seed in SEEDS:
        for name, title in models(seed):
            if not (ROOT / name / "complete.json").is_file():
                continue
            check = read(LAB / name / "export.json")
            if read(ROOT / name / "complete.json") != metadata(check["digest"]):
                raise RuntimeError("Study changed")
            if read(WIDTH / name / "screen.json")["digest"] != check["digest"]:
                raise RuntimeError("Guard mismatch")
            if name != source(seed):
                if read(LAB / name / "binding.json") != plan(seed, name.split("_")[-1]):
                    raise RuntimeError("Recipe drift")
                if read(LAB / name / "replicate.json")["digest"] != check["digest"]:
                    raise RuntimeError("Replication mismatch")
            yield name, f"{title} · {seed}", seed


def interval(series):
    rng = random.Random(62461)
    n = len(series)
    if n != 24:
        raise ValueError("Wrong replication size")
    samples = sorted(sum(rng.choices(series, k=n)) / n for _ in range(2000))
    return f"{mean(series):+.2f} ({samples[50]:+.2f} to {samples[-51]:+.2f})"


def mapping(available):
    rows, physical = [], []
    for seed in SEEDS:
        path = ROOT / str(seed) / "scan.json"
        if not path.exists():
            continue
        data = read(path)
        if any(data[k] != v for k, v in identities(seed).items()):
            raise RuntimeError("Different scan")
        for arm, record in data["arms"].items():
            r0, r1, s0, s1 = zip(*record["measured"], strict=True)
            rows.append(
                f"| {TITLES[arm].split(' +')[0]} · {seed} | {record['predicted'][3]:+.2f} | {mean(r0):+.2f} | {mean(r1):+.2f} | {mean(s0):+.2f} | {interval(s1)} |"
            )
        for name, title, s in available:
            if s != seed or name == source(seed):
                continue
            changed = read(LAB / name / "replicate.json")["scores"]
            deltas = [
                [b - a for a, b in zip(original, new, strict=True)]
                for original, new in zip(data["baseline"], changed, strict=True)
            ]
            r0, r1, s0, s1 = zip(*deltas, strict=True)
            physical.append(
                f"| {title} | {mean(r0):+.2f} | {mean(r1):+.2f} | {mean(s0):+.2f} | {interval(s1)} |"
            )
    doc = [
        "## From activation changes to weight edits",
        "",
        "For each of 832 attention heads we measure how the log probability of the correct two digits would change if the output of that head were scaled slightly. We score both digits with the correct prefix. On twelve discovery families we prioritize subtraction when the target is second, penalizing a predicted loss on each of the other three tasks. We take 24 heads and move their output scales up or down by 25% in the predicted direction. Shifted uses other indices within the same layers. Opposite reverses the 24 directions.",
        "",
        "We also rank groups of four heads sharing a key and value projection. We sum sensitivities within a group for each prompt before taking their root mean square. Low sensitivity turns off the two lowest groups in every layer. Random chooses two groups per layer using a fixed seed. The first seed fixes these choices across replications.",
        "",
        "Predicted is the linear estimate for second-position subtraction on discovery data. The other columns measure actual changes in the correct answer’s log probability when we apply the entire intervention on 24 different families. Positive means more probability. The 95% intervals resample families 2,000 times and are exploratory.",
        "",
    ]
    if not rows:
        return doc + ["Waiting for replication and rollback checks.", ""]
    doc += [
        "| Activation change | Predicted | Read first | Read second | Subtract first | Subtract second (95%) |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "For the scale edits, we multiply the corresponding columns of the attention output weights. For the smaller models, we physically remove eight of 32 query heads and two of eight key and value heads from every block. The refit uses a regularized linear reconstruction of the original attention output from the retained heads. The energy control ranks groups by activation energy weighted by the squared output columns. Calibration uses separate text and discovery cases.",
        "",
        "Every export must leave its source fingerprint unchanged after rollback. We verify the saved model independently and require it to reproduce the merged model’s scores before evaluating free answers. Rounding and changes in the shape of matrix multiplications can change the results relative to activation interventions.",
        "",
    ]
    if physical:
        doc += [
            "| Reloaded edit | Read first | Read second | Subtract first | Subtract second (95%) |",
            "|---|---:|---:|---:|---:|",
            *physical,
            "",
        ]
    return doc


def study(tag, available):
    from width_report import lost

    title = "Ticket requests" if tag == "stock" else "Supplier budgets"
    rows, comparisons = [], []
    results = {}
    for name, label, seed in available:
        data = read(ROOT / name / f"{tag}.json")
        hits, changes = summarize(tag, data)
        results[name] = hits
        counts = [
            sum(hits[k].values())
            for k in (
                "read0",
                "read1",
                "subtract0",
                "subtract1",
                "read",
                "subtract",
                "all",
            )
        ]
        misses = (
            [lost(results["teacher"][k], hits[k]) for k in ("read", "subtract", "all")]
            if seed is not None and "teacher" in results
            else ["–"] * 3
        )
        rows.append(
            f"| {label} | "
            + " | ".join(
                map(
                    str,
                    [
                        *counts,
                        *misses,
                        *changes,
                        sum(not r["done"] for r in data["rows"]),
                    ],
                )
            )
            + " |"
        )
        if seed is not None and name != source(seed) and source(seed) in results:
            for k in ("read", "subtract", "all"):
                comparisons.append(
                    transitions(
                        results[source(seed)][k],
                        hits[k],
                        {"group": list(hits[k])},
                        f"{label} · {k}",
                    )
                )
    if not rows:
        return []
    doc = [
        f"### {title}",
        "",
        "| Model | Read first | Read second | Subtract first | Subtract second | Read | Subtract | All | Miss read | Miss subtract | Miss all | Read changes | Subtract changes | Cut off |",
        "|---|" + "---:|" * 13,
        *rows,
        "",
    ]
    if comparisons:
        doc += [
            "Gains and losses compare each edit with the unedited 2.45B source. Intervals resample whole families and do not adjust for multiple comparisons. Zero observed change cannot establish equivalence.",
            "",
            "| Edit and outcome | Gained | Lost | Net points | 95% interval |",
            "|---|---:|---:|---:|---:|",
            *comparisons,
            "",
        ]
    return doc


def costs(available):
    from loop_tasks import puzzles
    from operand_order import OUT
    from operand_order import summarize as by_order
    from subtraction import ROOT as SUB
    from subtraction_report import hiking_families
    from teacher_report import paired_questions, scores
    from training_sets import sets
    from width_report import grounded, lost

    rows, orders = [], []
    sources = {}
    for name, label, seed in available:
        if seed is None:
            continue
        src = name == source(seed)
        folder = WIDTH / name
        info = read(folder / "screen.json")
        qs = puzzles("fresh")
        routing = read(folder / "fresh.json")
        values = [
            hiking_families(SUB / name if src else ROOT / name, "" if src else "hike-")[
                0
            ],
            scores(read(folder / "previous.json"), sets()["dev"]),
            grounded(folder / "decisions.json", "dev"),
            paired_questions(qs, scores(routing, qs))[0],
        ]
        if src:
            sources[seed] = values
        if seed not in sources:
            continue
        stats = " | ".join(
            f"{sum(b.values())} | {lost(a, b)}"
            for a, b in zip(sources[seed], values, strict=True)
        )
        rows.append(
            f"| {label} | {info['parameters'] / 1e9:.3f} | {info['bytes'] / 1e9:.3f} | {routing['peak_gib']:.2f} | {routing['single_ms']:.1f} | {stats} |"
        )
        path = OUT / name if src else ROOT / name
        if (path / "order.json").is_file() and (
            not src or (path / "order-check.json").is_file()
        ):
            if src and read(path / "order-check.json")["model"] != info["digest"]:
                raise RuntimeError("Invalid order checkpoint")
            first, second, switch, stable, _, byname = by_order(
                read(path / "order.json")
            )
            orders.append(
                f"| {label} | {first} | {second} | {switch} | {byname} | {stable} |"
            )
    if not rows:
        return []
    doc = [
        "## Did the edits preserve earlier successes?",
        "",
        "These are reused development cases. Lost counts successes of the 2.45B model that the edit loses. Gains on other items do not cancel these losses. GB counts exported weight bytes in decimal units. GiB measures peak GPU allocation on the routing test. Time is median one-token routing latency.",
        "",
        "| Model | Params B | GB | GiB | ms | Hiking / 192 | Lost | Reason / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost |",
        "|---|" + "---:|" * 12,
        *rows,
        "",
    ]
    if orders:
        doc += [
            "On the earlier [museum order checks](reports/operands.md), Switch requires both answers correct when the requested city changes. Name requires both correct after the city order reverses. Stable requires all sixteen variants of one family.",
            "",
            "| Model | First / 128 | Second / 128 | Switch / 128 | Name / 128 | Stable / 16 |",
            "|---|---:|---:|---:|---:|---:|",
            *orders,
            "",
        ]
    return doc


def protection():
    rows = []
    for seed in SEEDS:
        path = ROOT / str(seed) / "protection.json"
        if not path.is_file():
            continue
        plan(seed, "guard")
        for arm, record in read(path)["arms"].items():
            after, before = zip(*record["measured"], strict=True)
            if len(after) != 64:
                raise RuntimeError("Wrong arithmetic check size")
            rows.append(
                f"| {TITLES[arm]} · {seed} | {record['norm']:.3f} | {record['cosine']:.3f} | {record['linear_rms']:.3f} | {mean(after):+.3f} | {mean(before):+.3f} |"
            )
    if not rows:
        return []
    return [
        "## Can we protect two-step subtraction?",
        "",
        "After the first edit failed on hiking problems we measured the sensitivity of each of 256 inventory answers to the head gains. Arithmetic projection removes components of the proposed edit along these directions using a regularized least-squares solve. The comparison scrambles head identities within each layer before the same solve. We match the length of the vector of gain changes, which does not guarantee equal changes in the underlying weights. We also test half steps.",
        "",
        "Cosine measures agreement with the original direction. Predicted RMS measures the root mean square change in log probability on the 256 calibration prompts. Lower is better for preserving their scores. The last two columns give actual mean changes during activation interventions on 64 separate inventory families. Each family varies the second sale and asks about stock after both sales or only the first. Zero means no average change and can hide individual losses. Check the reloaded models’ free answers above to see if this translates to successful reasoning.",
        "",
        "| Direction | Length | Cosine | Predicted RMS | Both sales | First only |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def joint(available):
    from binding_joint import OUT, metadata, metrics
    from width_report import lost

    doc = [
        "## Can it switch between one booking and both?",
        "",
        "This independent check was specified after the ticket and hiking results. On a ferry, we vary team order, change one team’s request, and approve the first team, the second team or both. We use 48 new families with new team names and number triples absent from the intervention data. First, Second and Both each require four correct answers. Single requires all eight one-team variants. All requires all twelve answers. Miss counts families the 120B teacher solves and the student loses. Each answer gets the same twelve-token limit.",
        "",
    ]
    rows, contrasts, by_model = [], [], {}
    for name, label, seed in available:
        path = OUT / name
        if not (path / "complete.json").is_file():
            continue
        identity = (
            path_for("teacher").name
            if seed is None
            else read(LAB / name / "export.json")["digest"]
        )
        if read(path / "complete.json") != metadata(identity):
            raise ValueError("Different booking experiment")
        data = read(path / "answers.json")
        hits = metrics(data)
        by_model[name] = hits
        values = [
            sum(hits[k].values()) for k in ("first", "second", "single", "both", "all")
        ]
        missed = (
            [lost(by_model["teacher"][k], hits[k]) for k in ("single", "both", "all")]
            if seed is not None and "teacher" in by_model
            else ["–"] * 3
        )
        rows.append(
            f"| {label} | "
            + " | ".join(
                map(str, [*values, *missed, sum(not r["done"] for r in data["rows"])])
            )
            + " |"
        )
        if seed is not None and name != source(seed) and source(seed) in by_model:
            for k in ("single", "both", "all"):
                contrasts.append(
                    transitions(
                        by_model[source(seed)][k],
                        hits[k],
                        {"group": list(hits[k])},
                        f"{label} · {k}",
                    )
                )
    if not rows:
        return doc + ["The matched booking comparison is pending.", ""]
    doc += [
        "| Model | First | Second | Single | Both | All | Miss single | Miss both | Miss all | Cut off / 576 |",
        "|---|" + "---:|" * 9,
        *rows,
        "",
    ]
    if contrasts:
        doc += [
            "Each change is relative to the same seed’s unedited 2.45B model. The exploratory intervals resample entire families.",
            "",
            "| Edit and outcome | Gained | Lost | Net points | 95% interval |",
            "|---|---:|---:|---:|---:|",
            *contrasts,
            "",
        ]
    return doc


def results():
    from argument_report import results as arguments
    from binding_margin_report import results as margins
    from binding_size_report import deployment
    from binding_tools import results as tools
    from dispatch_report import results as evidence
    from tool_names import report as aliases

    available = list(completed())
    doc = [
        "# Can attention edits help a small model use the right amount?",
        "",
        "We start from the [2.45B Conditional model](reports/width.md). Each problem names two people and their requested amounts. The model must pick the right amount or subtract it from a total. For each numerical family we vary who is mentioned first, which request is selected, an irrelevant person’s name and which calculation is needed. All sixteen prompts are answered independently. The direct answer limit is twelve tokens, without tools.",
        "",
        "Each setting has 32 new families. First and second refer to the position of the person whose amount matters. Each position requires four correct answers. Read and Subtract require eight correct answers each. All requires both. Miss counts successes of the 120B teacher that a student loses. Changes count answers that differ or are missing when only the irrelevant name changes, out of 128 pairs per task. Cut off counts unfinished answers out of 512.",
        "",
    ]
    if not any(seed is None for _, _, seed in available):
        doc += [
            "The matched teacher evaluation is pending. Teacher losses are unavailable.",
            "",
        ]
    for tag in TESTS:
        doc += study(tag, available)
    doc += (
        joint(available)
        + costs(available)
        + tools(available)
        + aliases()
        + evidence()
        + arguments()
        + deployment()
        + margins(available)
        + mapping(available)
        + protection()
    )
    return "\n".join(doc).rstrip() + "\n"
