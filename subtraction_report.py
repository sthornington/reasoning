"""Aggregate causal intervention measurements and direct subtraction responses."""

from loop_tasks import puzzles
from redistribute import GROUPS, layout
from redistribute import name as profile
from skills_probe import digest
from subtraction import COUNTS, EVAL, ROOT, names, narrow, tasks
from teacher_report import paired_questions, scores, transitions
from training_sets import sets
from width_study import ROOT as WIDTH
from width_study import SEEDS, label, parent, read

TITLES = {
    "contrast": "Paired correction",
    "ordinary": "Ordinary correction",
    "shuffled": "Shuffled targets",
    "random": "Random blocks",
    "weak": "Weakest blocks",
}
PROTECTED = {
    "top": "Keep selected six",
    "late": "Keep final six",
    "random": "Keep random six",
    "weak": "Keep weakest six",
}


def detail(seed):
    problems = sets()["dev"]
    inventory = {r.uid: r.answer for r in problems if r.domain == "inventory"}

    def checked(name):
        return scores(read(WIDTH / name / "previous.json"), problems)

    base, cut = parent(seed), narrow(seed)
    if not all((WIDTH / name / "screen.json").is_file() for name in (base, cut)):
        return []
    a, b = checked(base), checked(cut)
    dropped = {k for k in inventory if a[k] and not b[k]}
    losses = [
        r for r in read(WIDTH / cut / "previous.json")["rows"] if r["uid"] in dropped
    ]
    integers = [
        (r["pred"].strip(), inventory[r["uid"]])
        for r in losses
        if r["done"] and r["pred"].strip().isdecimal()
    ]
    wrong = [(pred, gold) for pred, gold in integers if pred[0] != gold[0]]
    last = sum(pred[-1] == gold[-1] for pred, gold in wrong)
    control = label(seed, 5120, "energy")
    note = ""
    if (WIDTH / control / "screen.json").is_file():
        c = checked(control)
        note = f" The energy ranking at identical size solved {sum(c[k] for k in inventory)} of {len(inventory)}."
    return [
        f"Seed {seed} solved {sum(a[k] for k in inventory)} of {len(inventory)} two-step subtraction problems before narrowing and {sum(b[k] for k in inventory)} after the context cut.{note} Of the {len(losses)} earlier successes lost to the context cut, {len(integers)} ended with a wrong integer. In {len(wrong)} the first digit was wrong, including {last} with the last digit still right.",
        "",
    ]


def contrasts(stable):
    parts = {s: [(s, str(i)) for i in range(COUNTS[s])] for s in EVAL}
    outcomes = {
        model: {
            key: int(key[1] in hits)
            for keys, hits in zip(parts.values(), groups, strict=True)
            for key in keys
        }
        for model, groups in stable.items()
    }
    comparisons = []
    for seed in SEEDS:
        cut = narrow(seed)
        paired = f"sum_{seed}_contrast"
        ordinary = f"sum_{seed}_ordinary"
        protect = profile(seed, "top")
        for a, b, title in [
            (cut, paired, "Paired vs narrowed"),
            (cut, ordinary, "Ordinary vs narrowed"),
            (f"sum_{seed}_random", paired, "Paired vs random blocks"),
            (ordinary, paired, "Paired vs ordinary"),
            (cut, protect, "Keep selected vs narrowed"),
            (profile(seed, "late"), protect, "Keep selected vs final six"),
            (profile(seed, "random"), protect, "Keep selected vs random six"),
        ]:
            if a in outcomes and b in outcomes:
                comparisons.append(
                    transitions(outcomes[a], outcomes[b], parts, f"{title} · {seed}")
                )
    if not comparisons:
        return []
    return [
        "Gains and losses compare the first method with the second on 192 families. Each requires all four answers correct. Approximate 95% intervals resample whole families separately for the two change sizes. These exploratory comparisons share test data and have no multiple-comparison correction.",
        "",
        "| Comparison | Gained | Lost | Net points | 95% interval |",
        "|---|---:|---:|---:|---:|",
        *comparisons,
        "",
    ]


def results(grounded):
    doc = ["## Can subtraction be repaired without adding weights?", ""]
    for seed in SEEDS:
        doc += detail(seed)
    doc += [
        "A shop sells notebooks on two days. Changing Tuesday’s sales by ten should affect the inventory after Tuesday and leave Monday’s balance unchanged. On 32 calibration families we temporarily replace one narrowed feed-forward output with the parent block’s output on the same input. We measure whether the correct tens digit gains ground over the other possible digit, subtracting the shift on the Monday controls. A larger positive change is better.",
        "",
    ]
    groups = ROOT / "selection.json"
    if groups.exists():
        spec = read(groups)
        if spec["map"] != digest(tasks("map")):
            raise ValueError("Changed subtraction probes")
        blocks = ", ".join(map(str, spec["groups"]["top"]))
        doc += [
            f"The six selected blocks are {blocks}, numbered from zero. The table tests all six together on 48 independent families. The parent column shows how much the margin changes with every original block restored. These are changes in logit differences under a fixed response prefix. They measure sensitivity to the changed digit. The free answers below test whether the model can actually calculate the result.",
            "",
            "| Seed | Full parent | Selected six | Random six | Weakest six |",
            "|---|---:|---:|---:|---:|",
        ]
        for seed in SEEDS:
            path = ROOT / str(seed) / "scan.json"
            if path.is_file():
                scan = read(path)
                if (
                    scan["replicate"] != digest(tasks("replicate"))
                    or scan["selection"] != spec["groups"]
                ):
                    raise ValueError("Scan mismatch")
                doc.append(
                    f"| {seed} | "
                    + " | ".join(
                        f"{scan['effects'][k]['net']:+.3f}"
                        for k in ("gap", "top", "random", "weak")
                    )
                    + " |"
                )
        doc.append("")
    doc += [
        "A ridge fit on 128 separate families predicts the missing parent output from retained channels at the answer position. Only six down projections change, with no extra parameters. The control fits use the same number of observations. Each candidate is saved, reloaded and scored without access to its parent.",
        "",
        "A second test keeps six original feed-forward blocks intact. Seventeen others keep 4,160 channels each and three keep 4,096. This uses exactly as many parameters as keeping 5,120 channels throughout. The final six blocks control for a simple preference for late layers. The local loader reads the individual widths from the checkpoint.",
        "",
        "The new questions are about hiking distances. Each column requires both variants correct on 96 pairs. A stable family requires both Sunday answers to change correctly and both Saturday answers to stay correct. The test with changes of one kilometer probes transfer beyond the ten-unit changes used for discovery. Every response has a 12-token cap.",
        "",
    ]
    answers = []
    collateral = []
    labels = [("teacher", "120B teacher", None)]
    stable = {}
    controls = {}
    routes = puzzles("fresh")
    for seed in SEEDS:
        for name in names(seed):
            title = (
                "Parent"
                if name == parent(seed)
                else "Narrowed"
                if name == narrow(seed)
                else TITLES[name.split("_")[-1]]
            )
            labels.append((name, f"{title} · {seed}", seed))
        for arm in GROUPS:
            labels.append((profile(seed, arm), f"{PROTECTED[arm]} · {seed}", seed))
    for name, title, seed in labels:
        folder = ROOT / name
        if not (folder / "complete.json").is_file():
            continue
        verified = read(folder / "complete.json")
        if verified["budget"] != 12:
            raise ValueError("Answer cap changed")
        counts = []
        stable[name] = []
        for split in EVAL:
            q = tasks(split)
            binary, groups = paired_questions(
                q, scores(read(folder / f"{split}.json"), q)
            )
            hits = {
                kind: {key.split("-")[-1] for key in keys if binary[key]}
                for kind, keys in groups.items()
            }
            stable[name].append(hits["after"] & hits["before"])
            counts.extend(
                [
                    len(hits["after"]),
                    len(hits["before"]),
                    len(hits["after"] & hits["before"]),
                ]
            )
        answers.append("| " + title + " | " + " | ".join(map(str, counts)) + " |")
        if name != "teacher":
            checks = read(WIDTH / name / "screen.json")
            if verified["identity"] != checks["digest"]:
                raise RuntimeError("Changed candidate")
            if name.startswith("protect_") and checks["ffn_widths"] != layout(
                seed, name.split("_")[-1]
            ):
                raise ValueError("Wrong protected blocks")
            previous = read(WIDTH / name / "previous.json")
            earlier = scores(previous, sets()["dev"])
            inventory = sum(
                earlier[r["uid"]]
                for r in previous["rows"]
                if r["domain"] == "inventory"
            )
            fresh = read(WIDTH / name / "fresh.json")
            tests = [
                earlier,
                grounded(WIDTH / name / "decisions.json", "dev"),
                paired_questions(routes, scores(fresh, routes))[0],
            ]
            controls[name] = [{k for k, v in row.items() if v} for row in tests]
            if list(map(len, controls[name])) != [
                checks[k] for k in ("reason", "archive", "pairs")
            ]:
                raise ValueError("Unverified control")
            values = []
            for idx, successes in enumerate(controls[name]):
                ref = controls.get(narrow(seed))
                losses = (
                    len(ref[idx] - successes)
                    if ref is not None and name != parent(seed)
                    else "–"
                )
                values.extend([str(len(successes)), str(losses)])
            collateral.append(
                f"| {title} | {inventory} | "
                + " | ".join(values)
                + f" | {checks['bytes'] / 1e9:.3f} | {fresh['single_ms']:.1f} | {fresh['peak_gib']:.2f} |"
            )
    if answers:
        doc += [
            "| Model | Ten · change | Ten · fixed | Ten · stable | One · change | One · fixed | One · stable |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *answers,
            "",
        ]
    doc += contrasts(stable)
    if collateral:
        doc += [
            "Here losses are individual successes of the uniformly narrowed context model that the edit breaks. Subtraction is a subset of the 283 prior questions. All edits and uneven layouts have 2,447,539,200 parameters. Timing and memory use the same routing test as above.",
            "",
            "| Model | Subtraction / 48 | All prior / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost | GB | ms | GiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *collateral,
            "",
        ]
    if "teacher" in stable:
        ten, one = stable["teacher"]
        doc += [
            "The teacher comparison here measures direct responses within 12 tokens. Each missed family was fully correct for the teacher.",
            "",
            f"| Model | Missed ten / {len(ten)} | Missed one / {len(one)} |",
            "|---|---:|---:|",
            *(
                f"| {title} | {len(ten - stable[name][0])} | {len(one - stable[name][1])} |"
                for name, title, seed in labels
                if seed and name in stable
            ),
            "",
        ]
    return doc
