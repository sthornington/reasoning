"""Publish aggregate causal contrasts and unassisted decisions, with family-level uncertainty."""

from statistics import mean

from condition_report import interval
from followups import row
from infer import path_for
from relay_edit import checked, scanfile, spec
from relay_study import (
    DESIGN,
    MODES,
    ROOT,
    TESTS,
    candidates,
    check,
    edited,
    panel,
    path,
    protocol,
    source,
)
from skills_probe import LAB
from width_study import SEEDS, read


def scores(rows, split):
    hits = set()
    invalid = cuts = 0
    for i, (q, r) in enumerate(zip(panel(split), rows, strict=True)):
        if q.uid != r["uid"]:
            raise ValueError("Reordered relay answers")
        if not r["done"]:
            cuts += 1
        elif r["answer"] == q.gold:
            hits.add(i)
        elif len(r["answer"]) != 1 or r["answer"] not in q.options:
            invalid += 1
    pairs = {i for i in hits if not i & 2 and i ^ 2 in hits}
    complete = {i // 8 for i in range(0, len(rows), 8) if set(range(i, i + 8)) <= hits}
    return hits, pairs, complete, invalid, cuts


def comparison(a, b, split):
    values = [
        100
        * (sum(j in a for j in range(i, i + 8)) - sum(j in b for j in range(i, i + 8)))
        / 4
        for i in range(0, len(panel(split)), 8)
    ]
    return len(a - b), len(b - a), f"{mean(values):+.2f}", interval(values)


def training_changes(split, direct, long):
    """Partition the teacher's actual training targets, including exclusions."""
    if split == "fit":
        from relay_edit import matched

        labels = matched(direct, long)
        used = {
            q.prompt
            for q, target in zip(panel(split), labels["direct"], strict=True)
            if target is not None
        }
    elif split == "depth_fit":
        from depth_fit import matched

        used = {r["user"] for r in matched(direct, long)["key"]}
    else:
        raise ValueError("Only audit the training panels")

    counts = {}
    for q, a, b in zip(panel(split), direct, long, strict=True):
        stage = (
            "Two tables"
            if split == "fit"
            else f"Six tables · step {q.uid.split('-')[-2]}"
        )
        totals = counts.setdefault(stage, [0] * 8)
        totals[6] += a["tokens"]
        totals[7] += b["tokens"]
        x, y = a["answer"], b["answer"]
        if q.prompt not in used:
            column = 5
        elif x == y == q.gold:
            column = 0
        elif y == q.gold:
            column = 1
        elif x == q.gold:
            column = 2
        else:
            column = 3 if x == y else 4
        totals[column] += 1
    if sum(sum(v[:5]) for v in counts.values()) != len(used):
        raise ValueError("Audit does not match the fitted sample")
    return counts


def teacher_progress():
    """Count checked answers from the active collection, including resumable batches."""
    totals = []
    for split, title in (
        ("fit", "Two steps, training"),
        ("test", "Two steps, new wording"),
        ("longer", "Three steps"),
        ("distance", "Six tables, development"),
        ("depth_fit", "Six tables, training"),
        ("depth_final", "Six tables, new wording"),
    ):
        counts = []
        for mode in ("direct", "deliberating"):
            final = path("teacher", split, mode)
            n = 0
            for f in (final, final.with_suffix(".partial"), final):
                try:
                    record = read(f)
                except FileNotFoundError:
                    continue
                n = len(check(record, path_for("teacher").name, split, mode, f != final))
                break
            counts.append(f"{n}/{len(panel(split))}")
        totals.append(row(title, *counts))
    return [
        "The 120B teacher collects both response modes in one GPU session. These counts show saved responses. [Accuracy and transfer](reports/cognition.md#can-the-student-carry-a-result-into-a-second-step) use completed panels.",
        "",
        "| Questions | Direct | Deliberating |",
        "|---|---:|---:|",
        *totals,
        "",
    ]


def supervision_audit():
    rows = []
    for split in ("fit", "depth_fit"):
        modes = ("direct", "deliberating")
        if not all(path("teacher", split, m).is_file() for m in modes):
            continue
        responses = [
            check(read(path("teacher", split, m)), path_for("teacher").name, split, m)
            for m in modes
        ]
        for title, values in training_changes(split, *responses).items():
            rows.append(row(title, *values))
    if not rows:
        return []
    return [
        "### Which training answers does deliberation change?",
        "",
        "These are training targets from the same 120B teacher. A correction turns a wrong direct answer into a right one. A regression does the reverse. The next two columns separate identical mistakes from different mistakes. Teacher fits exclude a prompt if either reply fails to finish with a single uppercase letter. Generated token totals include excluded replies. These counts measure the quality and cost of supervision. Transfer requires independent student tests.",
        "",
        "| Training task | Both right | Corrections | Regressions | Same mistake | Different mistakes | Excluded | Direct tokens | Deliberating tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def mechanism(title, state, site, results):
    same = results[site + "_same"]
    change = results[site + "_change"]
    delta = results[site]
    if any(
        len(arr) != DESIGN["replicate"][1]
        for arr in (same, change, delta, results["clean"])
    ):
        raise ValueError("Incomplete replication")
    total = 0
    for a, b, d in zip(same, change, delta, strict=True):
        if len(a) != 8 or len(b) != 8 or abs(mean(a) - mean(b) - d) > 1e-5:
            raise ValueError("Bad relay contrasts")
        total += sum(x > 0 and y < 0 for x, y in zip(a, b, strict=True))
    return row(
        title,
        site,
        state["sites"][site],
        *(f"{mean(map(mean, v)):+.3f}" for v in (results["clean"], same, change)),
        f"{mean(delta):+.3f}",
        interval(delta),
        total,
    )


def results():
    out = [
        "## Can the student carry a result into a second step?",
        "",
        "Follow two shuffled tables from a station through a box to a gate. For each problem we change the starting alphabet, the box reached and the final table independently. The eight versions include two distinct ways to the same box. The two final tables have no gate letters in common.",
        "",
        "The free test changes the story to parcels, lockers and exits. A second test keeps the original wording and adds a depot, requiring three steps. No answers, interventions or tools are provided at test time. A pair requires two correct letters when changing just the start. All requires all eight versions. Invalid counts finished replies outside the four possible outputs. Cut counts timeouts. The 120B teacher gets either 24 or 768 tokens and the direct students get 24.",
        "",
        "Lost counts pairs the student missed against the teacher in each mode. These tests use new families. They do not establish general reasoning equivalence.",
        "",
    ]
    table, contrasts, causal, discovery = [], [], [], []
    for split in ("fit", *TESTS):
        n = DESIGN[split][1]
        title = {"fit": "Training", "test": "New wording", "longer": "Three steps"}[
            split
        ]
        teachers = {}
        for mode in MODES:
            f = path("teacher", split, mode)
            if not f.is_file():
                continue
            hit, pairs, all8, invalid, cut = scores(
                check(read(f), path_for("teacher").name, split, mode), split
            )
            teachers[mode] = pairs
            table.append(
                row(
                    title,
                    "120B " + mode,
                    f"{len(hit)}/{8 * n}",
                    f"{len(pairs)}/{4 * n}",
                    f"{len(all8)}/{n}",
                    invalid,
                    cut,
                    "–",
                    "–",
                )
            )
        if split == "fit":
            continue
        for seed in SEEDS:
            if not scanfile(seed).is_file():
                continue
            state = checked(seed)
            if split == TESTS[0]:
                discovery.extend(
                    row(seed, layer, f"{mean(values):+.3f}")
                    for layer, values in state["discovery"].items()
                )
            available = {}
            names = candidates(seed)
            for name, model_label in names.items():
                student = f"{model_label} · {seed}"
                if name == source(seed) and split == TESTS[0]:
                    causal.extend(
                        mechanism(student, state, k, state["replication"])
                        for k in state["sites"]
                    )
                done = ROOT / name / "complete.json"
                if not done.is_file():
                    continue
                fp = read(LAB / name / "export.json")["digest"]
                if read(done) != {"model": fp, "splits": list(map(protocol, TESTS))}:
                    raise ValueError("Wrong relay report source")
                if name != source(seed):
                    arm = name.rsplit("_", 1)[1]
                    result = read(LAB / name / "relay.json")
                    if result["model"] != fp or result["spec"] != spec(seed, arm):
                        raise ValueError("Unmatched edit")
                    if split == TESTS[0]:
                        causal.extend(
                            mechanism(student, state, k, result["replication"])
                            for k in state["sites"]
                        )
                elif fp != state["meta"]["source"]:
                    raise ValueError("Relay source mismatch")
                data = read(path(name, split, "direct"))
                hit, pairs, all8, invalid, cut = scores(
                    check(data, fp, split, "direct"), split
                )
                available[name] = pairs
                table.append(
                    row(
                        title,
                        student,
                        f"{len(hit)}/{8 * n}",
                        f"{len(pairs)}/{4 * n}",
                        f"{len(all8)}/{n}",
                        invalid,
                        cut,
                        *(
                            len(teachers[k] - pairs) if k in teachers else "–"
                            for k in MODES
                        ),
                    )
                )
            for a, b in [
                ("key", None),
                ("key", "keyplain"),
                ("cross", None),
                ("cross", "plain"),
                ("cross", "sham"),
                ("cross", "quick"),
                ("cross", "weak"),
            ]:
                x = edited(seed, a)
                y = edited(seed, b) if b else source(seed)
                if x in available and y in available:
                    contrasts.append(
                        row(
                            seed,
                            title,
                            names[x],
                            names[y],
                            *comparison(available[x], available[y], split),
                        )
                    )
    if table:
        out += [
            "| Panel | Model | Right | Pairs | All | Invalid | Cut | Lost, direct | Lost, deliberating |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *table,
            "",
        ]
    else:
        out += ["Free generations are pending.", ""]
    if contrasts:
        out += [
            "Each comparison counts complete pairs gained or lost by X against Y. The 95% interval resamples whole families 2,000 times.",
            "",
            "| Seed | Panel | X | Y | Gained | Lost | Net pp | 95% interval |",
            "|---|---|---|---|---:|---:|---:|---|",
            *contrasts,
            "",
        ]
    out += supervision_audit()
    out += [
        "### What moves when the intermediate state changes?",
        "",
        "We replace the four token states at the end of the first question, before the model has seen the final table. The donor uses a different starting alphabet and output table. Compare a donor reaching the same box with a donor reaching a different box. The recipient still needs its own table. Copying the donor’s final answer always fails.",
        "",
        "The margin is the original correct gate logit minus the alternative gate logit. Clean uses no intervention. Same and Changed use the two donors. Effect is Same minus Changed. A positive effect indicates sensitivity to the changed start. A switch requires a positive margin for Same and a negative one for Changed. This two-letter comparison cannot establish which token the model would actually generate.",
        "",
        "We select the strongest signed effect and the remaining effect closest to zero on 12 discovery families. We measure the frozen choices on 16 other families. Intervals resample those families, with eight prompts kept together. Layers start at zero. The first scan measures the starting model. Edited rows require a separate reload.",
        "",
    ]
    if causal:
        out += [
            "| Model | Site | Layer | Clean | Same | Changed | Effect | 95% interval | Switch /128 |",
            "|---|---|---:|---:|---:|---:|---:|---|---:|",
            *causal,
            "",
            "| Discovery seed | Layer | Effect |",
            "|---|---:|---:|",
            *discovery,
            "",
        ]
    out += [
        "The fits edit query and value weights in the same six layers. Each training batch contains two eight-prompt families. Exchange moves the intermediate states in one family and trains against the answer for the resulting combination. Ordinary training presents the same labels without moving states. Same box changes the donor alphabet but preserves the intermediate answer. The weak site changes only the layer of the exchange. Key uses answers from the generator. The teacher fits use the same prompts with single-letter replies from both modes, including errors. [Protocol and checks](ACTIVATIONS.md).",
        "",
    ]
    return out + depth_results() + visit_results()


def depth_scores(rows, split="distance"):
    """Partition all replies using disjoint alphabets for each intermediate step."""
    import re

    from relay_depth import STUDY

    _, count, levels = STUDY[split]
    output = {k: [set(), set(), 0, 0, 0, 0, 0, 0] for k in levels}
    tables = {}
    for q, r in zip(panel(split), rows, strict=True):
        family, depth, j = map(int, q.uid.split("-")[-3:])
        if q.uid != r["uid"]:
            raise ValueError("Incorrect depth alignment")
        edges = dict(re.findall(r"([A-Z]) -> ([A-Z])", q.prefix))
        route = [re.search(r"(?:Start at|Begin on) ([A-Z])\.", q.prompt)[1]]
        for _ in range(6):
            route.append(edges[route[-1]])
        known = tables.setdefault(family, q.prefix)
        valid = set(edges) | set(edges.values())
        if (
            len(valid) != 21
            or known != q.prefix
            or q.gold != route[depth]
            or q.gold not in q.options
        ):
            raise ValueError("Bad depth fixture")
        item = output[depth]
        answer = r["answer"]
        if not r["done"]:
            item[7] += 1
        elif answer == q.gold:
            item[0].add((family, j))
        elif answer in set(q.options):
            item[2] += 1
        elif answer in route:
            item[3 if route.index(answer) < depth else 4] += 1
        elif answer in valid:
            item[5] += 1
        else:
            item[6] += 1
    for item in output.values():
        item[1].update(
            f for f in range(count) if all((f, j) in item[0] for j in range(3))
        )
        if len(item[0]) + sum(item[2:]) != count * 3:
            raise ValueError("Incomplete depth panel")
    return output


def depth_results():
    from relay_depth import COUNT, LEVELS, SPLIT, done

    rows, changes = [], []
    data = {}
    models = [("teacher", "120B", m) for m in MODES]
    for seed in SEEDS:
        models.extend(
            (name, f"{title} · {seed}", "direct")
            for name, title in candidates(seed).items()
        )
    for name, title, mode in models:
        marker = done(name)
        if not marker.is_file() and not (
            name == "teacher" and path(name, SPLIT, mode).is_file()
        ):
            continue
        identity = (
            path_for("teacher").name
            if name == "teacher"
            else read(LAB / name / "export.json")["digest"]
        )
        if marker.is_file() and read(marker) != {
            "model": identity,
            "protocol": protocol(SPLIT),
        }:
            raise ValueError("Mismatched depth checkpoint")
        active = depth_scores(
            check(read(path(name, SPLIT, mode)), identity, SPLIT, mode)
        )
        data[name, mode] = active
        for steps, (answers, groups, *errors) in active.items():
            missing = [
                len(data["teacher", m][steps][1] - groups)
                if ("teacher", m) in data and name != "teacher"
                else "–"
                for m in MODES
            ]
            rows.append(
                row(title, mode, steps, len(answers), len(groups), *errors, *missing)
            )
    for seed in SEEDS:
        titles = candidates(seed)
        for a, b in [
            ("key", "keyplain"),
            ("key", None),
            ("keyplain", None),
            ("cross", "plain"),
            ("cross", None),
            ("cross", "quick"),
            ("cross", "sham"),
            ("cross", "weak"),
        ]:
            x = edited(seed, a)
            y = edited(seed, b) if b else source(seed)
            if (x, "direct") not in data or (y, "direct") not in data:
                continue
            for steps in LEVELS:
                first, second = [data[n, "direct"][steps][1] for n in (x, y)]
                vals = [100 * ((i in first) - (i in second)) for i in range(COUNT)]
                changes.append(
                    row(
                        seed,
                        titles[x],
                        titles[y],
                        steps,
                        len(first - second),
                        len(second - first),
                        f"{mean(vals):+.2f}",
                        interval(vals),
                    )
                )
    out = [
        "### Can the model stop after the requested number of steps?",
        "",
        "This follow-up uses 24 fresh sets of six tables because the original two-step test was at ceiling. We show the same tables for all three depths. Change the starting letter and the requested number of steps independently. Right counts exact replies out of 72 per depth. All requires all three starts on a set. Lost counts sets solved by the teacher and missed by the student.",
        "",
        "Each stage has three unique letters. Other start means the response belongs to the requested stage but to a different route. Early and Late mean a letter on the correct route at an earlier or later stage. Both means a different route and stage. Outside includes other replies. Cut counts unfinished replies. These are properties of the final letters. They do not identify how the answer was computed.",
        "",
    ]
    if rows:
        out += [
            "| Model | Mode | Steps | Right | All /24 | Other start | Early | Late | Both | Outside | Cut | Lost, direct | Lost, deliberating |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
        ]
    if changes:
        out += [
            "Changes compare complete sets at a fixed depth. The 95% intervals resample whole sets 2,000 times. An identical score on these sets does not establish equivalence.",
            "",
            "| Seed | X | Y | Steps | Gained | Lost | Net pp | 95% interval |",
            "|---|---|---|---:|---:|---:|---:|---|",
            *changes,
            "",
        ]
    return out


def start_control(rows, split, step):
    """Keep responses fixed. Average correct counts over all six start assignments."""
    from relay_depth import STUDY

    _, count, levels = STUDY[split]
    if step not in levels:
        raise ValueError("No such depth")
    groups = [[] for _ in range(count)]
    for q, r in zip(panel(split), rows, strict=True):
        family, depth, j = map(int, q.uid.split("-")[-3:])
        if q.uid != r["uid"]:
            raise ValueError("Reordered routes")
        if depth == step:
            if j != len(groups[family]):
                raise ValueError("Unpaired route")
            groups[family].append((q.gold, r["answer"] if r["done"] else None))
    right = stage = 0
    distinct = [0, 0, 0]
    differences = []
    for group in groups:
        targets = {gold for gold, _ in group}
        if len(group) != 3 or len(targets) != 3:
            raise ValueError("Missing or duplicate start")
        matches = sum(gold == answer for gold, answer in group)
        here = [answer for _, answer in group if answer in targets]
        if len(here) == 3:
            distinct[len(set(here)) - 1] += 1
        right += matches
        stage += len(here)
        # Every at-stage letter is right for one start out of three.
        differences.append(100 * (3 * matches - len(here)) / 9)
    return stage, right, stage / 3, distinct, differences


def start_row(rows, split, step):
    stage, right, expected, distinct, excess = start_control(rows, split, step)
    return (
        stage,
        right,
        f"{expected:.1f}",
        f"{mean(excess):+.2f}",
        interval(excess),
        *distinct,
    )


def start_table(values, heldout=False):
    explanation = [
        "### Do the answers still depend on the starting letter?",
        "",
        "Hold the answers and the requested step fixed. Reassign the three starts in all six possible ways within each table set. A letter at the right step scores once in three assignments on average. Other replies always score zero. Shuffled is this exact mean count. Excess is the actual accuracy minus that reference in percentage points over all 72 questions. The 95% intervals resample whole sets 2,000 times. This diagnostic uses the existing trials.",
        "",
        "One, Two and Three count sets where all three answers landed at the requested step, grouped by the number of distinct replies. Even three different replies can be in the wrong order. These rows compare all three teacher depths with the six-step student trials on the original development wording.",
        "",
    ]
    if heldout:
        explanation = [
            "### Does the correspondence survive new wording?",
            "",
            "Repeat the [start reassignment comparison](reports/cognition.md#do-the-answers-still-depend-on-the-starting-letter) on 24 held-out sets. One, Two and Three count distinct letters when all three starts reach the requested stage. Excess counts percentage points above the mean over all six assignments.",
            "",
        ]
    return explanation + [
        "| Wording | Model | Mode | Steps | At step | Right | Shuffled | Excess pp | 95% interval | One | Two | Three |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        *values,
        "",
    ]


def visit_results():
    from depth_exchange import ARMS, SPAN, STARTS, checked, directory, info, name
    from relay_depth import LEVELS, SPLIT

    out = [
        "### Does revisiting six layers help complete the route?",
        "",
        "Change just the requested step count. At the last prompt token, replace the residual update across six layers with the update from the altered prompt. Measure how far the preference shifts from the original answer toward the other answer. Repeat with only the starting letter changed. Use all six ordered switches per factor, holding the other factor fixed. The strongest mean step effect on 12 separate sets picks a window for replication on 16 new sets. The second seed keeps the first choice.",
        "",
        "Repeat adds a second pass with one quarter of the residual update. Full repeats at normal strength. Boost scales the original update of each layer by 1.25 without revisiting. Repeated passes use 32 layer visits and the other conditions use 26. Each visit has its own cache. These are the same weights throughout. The generation comparison reuses the development questions where early stopping was observed.",
        "",
    ]
    scans = []
    summary = []
    controls = []
    for mode in MODES:
        teacher = path("teacher", SPLIT, mode)
        if teacher.is_file():
            rows = check(read(teacher), path_for("teacher").name, SPLIT, mode)
            for depth in LEVELS:
                controls.append(
                    row("Original", "120B", mode, depth, *start_row(rows, SPLIT, depth))
                )
    for seed in SEEDS:
        folder = directory(seed)
        if not (folder / "scan.json").is_file():
            continue
        state = checked(seed)
        for start in STARTS:
            k = str(start)
            discovery = state["discovery"][k]
            rep = state["replication"][k]
            leader = state["replication"][str(state["window"])]["depth"]
            diff = [a - b for a, b in zip(leader, rep["depth"], strict=True)]
            scans.append(
                row(
                    seed,
                    f"{start}–{start + SPAN - 1}",
                    "Yes" if start == state["window"] else "No",
                    f"{mean(discovery['depth']):+.3f}",
                    f"{mean(rep['depth']):+.3f}",
                    interval(rep["depth"]),
                    interval(diff) if start != state["window"] else "–",
                    f"{mean(rep['start']):+.3f}",
                    interval(rep["start"]),
                )
            )
        if not (folder / "complete.json").is_file():
            continue
        if read(folder / "complete.json") != info(seed):
            raise ValueError("Stale loop run")

        def load(n, fp=state["info"]["model"]):
            rows = check(read(path(n, SPLIT, "direct")), fp, SPLIT, "direct")
            return depth_scores(rows), rows

        base, original = load(source(seed))
        layouts = [("–", "ordinary", base, original)]
        for start in STARTS:
            for arm in ARMS:
                layouts.append((start, arm, *load(name(seed, start, arm))))
        for start, arm, values, rows in layouts:
            title = f"Starting model · {seed}"
            mode = arm if start == "–" else f"{arm} at {start}"
            controls.append(row("Original", title, mode, 6, *start_row(rows, SPLIT, 6)))
            for depth in LEVELS:
                hits, all3, *errors = values[depth]
                ref = base[depth][1]
                summary.append(
                    row(
                        seed,
                        start,
                        arm,
                        depth,
                        len(hits),
                        len(all3),
                        *errors,
                        len(all3 - ref),
                        len(ref - all3),
                    )
                )
    if scans:
        out += [
            "Step and Start measure changes in the logit margin. The paired difference is the chosen window’s step effect minus the row’s effect on the same replication sets. Intervals use 2,000 whole-set bootstrap samples.",
            "",
            "| Seed | Window | Chosen | Step discovery | Step replication | 95% interval | Paired difference 95% interval | Start replication | 95% interval |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
            *scans,
            "",
        ]
    if summary:
        out += [
            "| Seed | First layer | Layout | Steps | Right /72 | All /24 | Other start | Early | Late | Both | Outside | Cut | Sets gained | Sets lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *summary,
            "",
        ]
        out += start_table(controls)
    if not scans:
        out += ["Measurements are pending.", ""]
    return out
