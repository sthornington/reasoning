"""Check both directions of each instruction contrast and the separately saved edit."""

from binding import MARGINS, ROOT, TITLES, export
from binding_margin import KINDS, identity
from skills_probe import LAB
from width_study import SEEDS, read


def results(available):
    rows, forecasts = [], []
    done = {name for name, _, _ in available}

    def add(title, output):
        n = output["both"]
        gap = output["gap"]
        rows.append(
            f"| {title} | {n[0]} | {n[1]} | {n[2]} | {output['all']} | {gap[0]:+.2f} | {gap[1]:+.2f} | {gap[2]:+.2f} |"
        )

    for seed in SEEDS:
        path = ROOT / str(seed) / "margins.json"
        if not path.exists():
            continue
        stored = read(path)
        if stored["meta"] != identity(seed):
            raise RuntimeError("Contrast protocol has changed")
        add(f"Source · {seed}", stored["baseline"])
        for arm in MARGINS:
            label = f"{TITLES[arm]} · {seed}"
            artifact = stored["arms"][arm]
            add(f"{label} · activation", artifact["actual"])
            rms = " | ".join(f"{artifact['anchor_rms'][k]:.3f}" for k in KINDS)
            forecasts.append(
                f"| {label} | {stored['start']['all']} | {artifact['expected']['all']} | {rms} |"
            )
            name = export(seed, arm)
            if name not in done:
                continue
            check = read(LAB / name / "contrast.json")
            if check["digest"] != read(LAB / name / "export.json")["digest"]:
                raise RuntimeError("Different model in contrast trial")
            add(f"{label} · weights", check["summary"])

    if not rows:
        return []
    return [
        "## Does the teacher’s confidence about the operation transfer?",
        "",
        "Starting again from the 2.45B source, we compare the answers for first only, second only and both. For each pair we measure how strongly the 120B teacher prefers the correct digit at the first position where the answers differ. If the first digit is shared, both models receive it. We reverse the instruction on the same numbers to distinguish following the instruction from preferring a particular number.",
        "",
        "On 384 training prompts we measure how each of 832 attention heads affects each preference. A regularized linear fit aims to close shortfalls relative to the teacher. We give changes in the shared preference for one number a quarter of the weight of changes that follow the instruction. Three penalties discourage disturbances to arithmetic, routing and archive answers. All edits use the same total length of the vector of head gain changes.",
        "",
        "Fixed target replaces every teacher margin with six log units. Shuffled targets permutes the teacher scores between number triples while preserving the role of each comparison. Separate fits gives the two components equal weight. No preservation omits the three penalties. The source already received earlier teacher training. These controls test the added information from this particular set of teacher scores.",
        "",
        "On 64 different number triples in 32 families we check whether the preferred digit switches correctly in both directions. A, B and AB mean use the first amount, the second or both. All requires all three pairs. The last three columns show the average correct minus competing digit logit across both directions. These are restricted comparisons. Only the free answers above can establish transfer beyond these choices.",
        "",
        "| Intervention | A vs B | A vs AB | B vs AB | All / 64 | A vs B gap | A vs AB gap | B vs AB gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "These forecasts use training data. Before and predicted count triples passing all three comparisons out of 128. The last three columns are predicted root mean square changes in mean correct token log probability. Smaller changes indicate better local preservation. Check actual gains and losses in the deployment and earlier skills tables.",
        "",
        "| Edit | Before | Predicted | Inventory | Routing | Archive |",
        "|---|---:|---:|---:|---:|---:|",
        *forecasts,
        "",
    ]
