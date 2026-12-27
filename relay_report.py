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
    return out
