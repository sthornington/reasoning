"""Paired wording effects and reasoning-mode results, aggregated by family."""

from statistics import mean

from operand_controls import CELLS, OUT, attention, config, crossed, longer, sample
from operands import ROOT, TESTS, questions
from skills_probe import LAB
from teacher_report import scores
from width_study import SEEDS, read


def effects(hits):
    by_item = {
        k: {
            i: all(
                hits[f"pick-blind-{i}-{role}-{bit}-{k}"]
                for role in ("left", "right")
                for bit in range(2)
            )
            for i in sample("blind", 4)
        }
        for k in CELLS
    }
    deltas = []
    for slot in range(3):
        deltas.append(
            100
            * mean(
                int(by_item[k[:slot] + "1" + k[slot + 1 :]][i]) - int(by_item[k][i])
                for k in CELLS
                if k[slot] == "0"
                for i in by_item[k]
            )
        )
    stable = sum(all(by_item[k][i] for k in CELLS) for i in sample("blind", 4))
    return deltas, stable, [sum(by_item[k].values()) for k in CELLS]


def summarize(hits, tag):
    def success(i, roles):
        return all(
            hits[f"pick-{tag}-{i}-{role}-{bit}"] for role in roles for bit in range(2)
        )

    return [
        {i: int(success(i, roles)) for i in sample(tag, 2)}
        for roles in (("left", "right"), ("both",), ("left", "right", "both"))
    ]


def controls(completed):
    doc = [
        "## Does wording or time to think change the result?",
        "",
        "This diagnostic was added after the teacher failed every complete shopping family. It reuses a stratified subset of the problems. In the shopping comparison we vary three things independently. We replace an explicit exclusion with “only”, reverse the order of the prices and move the purchase statement to the end of the setup. Prices and answers stay fixed. The first change also removes a mention of the unpurchased item.",
        "",
    ]
    rows = []
    budgets = []
    direct = crossed()
    long = longer()
    teacher = {}
    extra = [entry for seed in SEEDS for entry in attention(seed)]
    for name, title, _ in [*completed, *extra]:
        folder = OUT / name
        if not (folder / "complete.json").is_file():
            continue
        record = read(folder / "complete.json")
        if (
            name.startswith("bind_")
            and record["model"] != read(LAB / name / "export.json")["digest"]
        ):
            raise RuntimeError("Different attention export")
        both = []
        for kind, qs in (("cross", direct), ("long", long)):
            data = read(folder / f"{kind}.json")
            meta = config(name, kind, qs)
            if any(meta[k] != data[k] for k in meta) or record != {
                "model": meta["model"]
            }:
                raise ValueError("Stale decision controls")
            both.append(scores(data, qs))
        deltas, stable, cells = effects(both[0])
        rows.append(
            f"| {title} | {stable} | "
            + " | ".join([*(f"{x:+.1f}" for x in deltas), *map(str, cells)])
            + " |"
        )
        for tag in TESTS:
            short = scores(read(ROOT / name / f"{tag}.json"), questions(tag))
            subset = [r for r in data["rows"] if r["uid"].startswith(f"pick-{tag}-")]
            before, after = [summarize(values, tag) for values in (short, both[1])]
            if name == "teacher":
                teacher[tag] = after[-1]
            miss = (
                sum(v and not after[-1][i] for i, v in teacher[tag].items())
                if tag in teacher and name != "teacher"
                else "–"
            )
            counts = [sum(x.values()) for x in (*before, *after)]
            label = "Museum" if tag == "test" else "Shopping"
            budgets.append(
                f"| {title} · {label} | "
                + " | ".join(map(str, counts))
                + f" | {miss} | {sum(not r['done'] for r in subset)} | {mean(r['length'] for r in subset):.1f} |"
            )
    if not rows:
        return doc + ["The matched comparisons are queued.", ""]
    return doc + [
        "Each column from 000 to 111 counts how many of 16 families pass all four single-purchase questions. The three digits refer to the changes above in order. Stable requires success across all eight versions. Effects are changes in percentage points, averaged over the four matched settings of the other two factors.",
        "",
        "| Model | Stable | Only | Price order | Purchase last | "
        + " | ".join(CELLS)
        + " |",
        "|---|" + "---:|" * 12,
        *rows,
        "",
        "We also rerun eight complete families per setting with the original wording. This comparison changes the reasoning mode and raises the cap from 12 to 768 tokens. One, Both and All count families out of eight. Miss counts complete successes of the deliberating teacher that the deliberating student lost. Cut off is out of 48 generations. Mean tokens includes any deliberation.",
        "",
        "| Model and setting | One 12 | Both 12 | All 12 | One 768 | Both 768 | All 768 | Miss | Cut off | Mean tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *budgets,
        "",
    ]
