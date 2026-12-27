"""Aggregate causal intervention measurements and direct subtraction responses."""

from skills_probe import digest
from subtraction import EVAL, ROOT, names, narrow, tasks
from teacher_report import paired_questions, scores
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


def results():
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
        "The new questions are about hiking distances. Each column requires both variants correct on 96 pairs. A stable family requires both Sunday answers to change correctly and both Saturday answers to stay correct. The test with changes of one kilometer probes transfer beyond the ten-unit changes used for discovery. Every response has a 12-token cap.",
        "",
    ]
    answers = []
    collateral = []
    labels = [("teacher", "120B teacher")]
    for seed in SEEDS:
        for name in names(seed):
            title = (
                "Parent"
                if name == parent(seed)
                else "Narrowed"
                if name == narrow(seed)
                else TITLES[name.split("_")[-1]]
            )
            labels.append((name, f"{title} · {seed}"))
    for name, title in labels:
        folder = ROOT / name
        if not (folder / "complete.json").is_file():
            continue
        verified = read(folder / "complete.json")
        if verified["budget"] != 12:
            raise ValueError("Answer cap changed")
        counts = []
        for split in EVAL:
            q = tasks(split)
            binary, groups = paired_questions(
                q, scores(read(folder / f"{split}.json"), q)
            )
            hits = {
                kind: {key.split("-")[-1] for key in keys if binary[key]}
                for kind, keys in groups.items()
            }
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
            previous = read(WIDTH / name / "previous.json")
            earlier = scores(previous, sets()["dev"])
            inventory = sum(
                earlier[r["uid"]]
                for r in previous["rows"]
                if r["domain"] == "inventory"
            )
            collateral.append(
                f"| {title} | {inventory} | {checks['reason']} | {checks['archive']} | {checks['pairs']} |"
            )
    if answers:
        doc += [
            "| Model | Ten · change | Ten · fixed | Ten · stable | One · change | One · fixed | One · stable |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *answers,
            "",
        ]
    if collateral:
        doc += [
            "| Model | Prior subtraction / 48 | All prior / 283 | Archive / 120 | Routes / 320 |",
            "|---|---:|---:|---:|---:|",
            *collateral,
            "",
        ]
    return doc
