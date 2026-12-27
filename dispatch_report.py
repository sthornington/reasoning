"""Score frozen evidence states separately from interactive MCP tests."""

from collections import Counter

from binding import source
from dispatch_study import ACTIONS, ROOT, outcomes, protocol
from infer import path_for
from skills_probe import LAB
from width_report import lost
from width_study import SEEDS, read


def participants():
    for name, label in [("teacher", "120B direct"), (source(SEEDS[0]), "2.45B source")]:
        marker = ROOT / name / "complete.json"
        if marker.exists():
            identity = (
                path_for(name).name
                if name == "teacher"
                else read(LAB / name / "export.json")["digest"]
            )
            if read(marker) != {
                "model": identity,
                "tests": [protocol(k) for k in ("fit", "test")],
            }:
                raise ValueError("Wrong decision experiment")
            yield name, label, identity


def results():
    rows = []
    actions = []
    references = {}
    for name, label, identity in participants():
        for split, title in (("fit", "Training"), ("test", "New wording")):
            data = read(ROOT / name / (split + ".json"))
            if data["model"] != identity:
                raise ValueError("Model changed")
            scores = outcomes(data, split)
            if name == "teacher":
                references[split] = scores
            misses = (
                [lost(a, b) for a, b in zip(references[split], scores, strict=True)]
                if name != "teacher" and split in references
                else ["–"] * 4
            )
            counts = [sum(v.values()) for v in scores]
            rows.append(
                f"| {label} | {title} | "
                + " | ".join(
                    map(
                        str,
                        [*counts, *misses, sum(not r["done"] for r in data["rows"])],
                    )
                )
                + " |"
            )
            if split == "test":
                for role, slots in (
                    ("Nothing", (0,)),
                    ("Card", (1,)),
                    ("Both", (2, 3)),
                ):
                    first = Counter(
                        r["text"].split()[0] if r["done"] and r["text"].strip() else ""
                        for i, r in enumerate(data["rows"])
                        if i % 4 in slots
                    )
                    actions.append(
                        f"| {label} | {role} | "
                        + " | ".join(str(first[k]) for k in ACTIONS)
                        + f" | {sum(v for k, v in first.items() if k not in ACTIONS)} |"
                    )
    if not rows:
        return []
    return [
        "## Can the model tell which evidence it lacks?",
        "",
        "This offline study uses fictional records and the same four action words as the public exercise. It follows the observation that the small model often answers before looking anything up. It trains on a fictional gauge registry and tests on new station names, dates, records and wording. The public tasks and their answers are excluded from training.",
        "",
        "We present each state independently. With no records the model should request a card. With only a card it should request the correct month. With both records it should compare the measurement with a threshold and cite the record number and value. Each of 48 families reverses the inequality and places the measurement on either side of the threshold. All requires all eight responses. Miss counts successes of the 120B teacher that the student loses. Cut off is out of 384 responses at a 24-token cap.",
        "",
        "| Model | Set | Card | Month | Read | All | Miss card | Miss month | Miss read | Miss all | Cut off |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "First words on the new wording show which action the model tried, regardless of whether it supplied the right argument. Other includes unfinished answers. The first two states each have 96 prompts. The state with both records has 192.",
        "",
        "| Model | Evidence given | FACT | WEB | YES | NO | Other |",
        "|---|---|---:|---:|---:|---:|---:|",
        *actions,
        "",
    ]
