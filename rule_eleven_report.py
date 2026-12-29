"""Report block 11 interventions and compare physical files at equal size."""

from statistics import median

import rule_eleven_prompt as prompt
import rule_eleven_time as timing
import rule_joint_trial as trial
import rule_joint_year as year
import rule_substeps as steps
from followups import row
from width_study import read

e = timing.e


def timing_report():
    tests, checks, swaps, regions = [], [], [], []
    labels = [v[2] for v in timing.cases()]
    for parent in e.PARENTS:
        if not timing.marker(parent).exists():
            continue
        data = timing.checked(parent)
        spans = prompt.checked(parent) if prompt.marker(parent).exists() else None
        for name in timing.BRANCHES:
            checks.append(row(parent, name, *data[name]["physical"]))
        for split, off in (("Initial", 0), ("Changed", 48)):
            s = slice(off, off + 48)

            def counts(values, section=s):
                return timing.counts(values[section], labels[section])

            original = counts(data["base"])
            tests.append(row(parent, split, "Neither", "–", *original))
            for name in timing.BRANCHES:
                arm = data[name]
                for mode in ("all", "earlier", "last"):
                    tests.append(row(parent, split, name, mode, *counts(arm[mode])))
                for tool, label in enumerate(("Database", "Web")):
                    a, b, c, d = timing.exchange(arm, data["base"], labels, off, tool)
                    swaps.append(
                        row(
                            parent,
                            split,
                            name,
                            label,
                            *(f"{v:+.4f}" for v in (a, b, a - b, c, d, c - d)),
                        )
                    )
            if spans:
                for i, region in enumerate(prompt.REGIONS):
                    width = median(r[i + 1] - r[i] for r in spans["edges"][s])
                    regions.append(
                        row(
                            parent,
                            split,
                            region,
                            f"{width:g}",
                            *counts(spans[region]["remove"]),
                            *counts(spans[region]["retain"]),
                        )
                    )
    if not checks:
        return []
    lines = [
        "### Where does block 11 affect the first decision?",
        "",
        "The [position test](ACTIVATIONS.md#does-block-11-process-evidence-or-decide-how-to-respond) compares intervention on the attention output or activated feed-forward features with independently zeroing the corresponding output matrix. Repeat is intact. Omit6 removes original block 6. Each run checks self substitution and exact restoration. Equal requires every logit to agree with the exported file when all positions are masked. Top requires only the leading token.",
        "",
        "| Parent | Branch | Equal /96 | Top /96 | Largest logit difference |",
        "|---|---|---:|---:|---:|",
        *checks,
        "",
        "Each split uses six topics with two thresholds and four evidence states. Changed uses different topics and wording. Earlier suppresses the branch at every position except the last. Needed and unnecessary count either tool token. Correct requires the intended first token, including a verdict on readings. The remaining arguments and the final decision are untested here.",
        "",
        "| Parent | Split | Suppressed | Positions | Needed /36 | Unnecessary /12 | Correct /48 |",
        "|---|---|---|---|---:|---:|---:|",
        *tests,
        "",
        "Each last-position exchange moves one branch between prompts with missing and supplied evidence in both directions. The signed mean across 24 exchanges is positive if the requested tool gains ground on readings or loses ground on missing cases. The control instead swaps thresholds with evidence unchanged. Net subtracts that control. The primary comparison is against the other tool. The verdict can change under the control.",
        "",
        "| Parent | Split | Branch | Tool | vs other | Control | Net | vs verdict | Control | Net |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *swaps,
        "",
    ]
    if regions:
        lines.extend(
            [
                "### Which parts of the prompt affect tool requests?",
                "",
                "The [segment test](ACTIVATIONS.md#which-earlier-positions-carry-the-tool-response) uses the same prompts. Remove suppresses block 11’s feed-forward contribution only on this segment. Retain suppresses it everywhere else. The prompt itself stays fixed. Tokens gives the median span length. Both the unmodified and fully suppressed predictions had to match the earlier test. A short segment can carry information gathered from other positions.",
                "",
                "| Parent | Split | Segment | Tokens | Remove needed /36 | Extra /12 | Correct /48 | Retain needed /36 | Extra /12 | Correct /48 |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *regions,
                "",
            ]
        )
    return lines


def layouts(files):
    if not steps.TEST.exists():
        return []
    scan = steps.results()
    groups = steps.config()[1]
    native = steps.tested()
    rows = []
    for k, (att, ff) in scan["winners"].items():
        costs = [
            f"{steps.j.cost(group, values[str(steps.mask([att, f]))]):.4f}"
            for group, values in zip(groups, scan["rows"], strict=True)
            for f in (att, ff)
        ]
        rec = files[k]
        top, error, ms = native[k]
        rows.append(
            row(
                k,
                steps.BASE[k],
                ", ".join(map(str, att)),
                ", ".join(map(str, ff)),
                len(steps.candidates(k, att)),
                *costs,
                f"{rec['parameters']:,}",
                f"{rec['bytes']:,}",
                f"{100 * (1 - rec['bytes'] / steps.fit.PARENT_BYTES):.2f}%",
                top,
                f"{error:.4g}",
                f"{ms:.2f}",
            )
        )
    return [
        "### Can a smaller block keep the original order of computations?",
        "",
        "Each [offset file](ACTIVATIONS.md#can-we-keep-the-needed-computation-at-the-same-deployment-size) removes exactly the attention sublayers in its whole-block control. It changes which feed-forward sublayers are cut. Both layouts use the same number of stored parameters including padding and the same file bytes in total. Each surviving sublayer keeps its own normalization and original weights. Blocks are numbered from zero.",
        "",
        "Layouts includes the whole-block control. The first two alternatives were specified in advance. The others minimize the task-balanced divergence on 22 selection prompts among shifted candidates. Lower is closer to the intact student. Check uses 22 other development prompts. The final columns compare the exported file with the activation intervention over both splits. Top counts identical first predictions. Error is the largest absolute difference in KL divergence.",
        "",
        f"Saved is relative to the intact {steps.fit.PARENT_BYTES:,}-byte file. Time is the median over 44 prompt processing times, each the median of three measurements with no hooks. The intact file took {native['intact'][2]:.2f} ms. These times exclude generation.",
        "",
        "| File | Control | Attention cuts | Feed-forward cuts | Layouts | Select whole | Offset | Check whole | Offset | Parameters | Bytes | Saved | Top /44 | Error | ms |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def differences(left, right):
    result = []
    for panel in ("first", "second"):
        pairs = list(zip(left[panel]["rows"], right[panel]["rows"], strict=True))
        if any(a["uid"] != b["uid"] for a, b in pairs):
            raise ValueError("Unmatched cases")
        result.append(sum(a != b for a, b in pairs))
    return result


def decisions(files):
    import rule_joint_report as r

    pairs = {k: parent for k, (parent, _) in e.EDITS.items()}
    if steps.TEST.exists():
        pairs.update(steps.BASE)
    rows, openings, checks = [], [], []
    for task, labels in (
        ("direct", ("All searches", "All readings")),
        ("year", ("Both Search", "Both Read")),
        ("fresh", ("All pairs", "games")),
    ):
        arms = [
            (k, base) for k, base in pairs.items() if task != "fresh" or k in steps.ARMS
        ]
        ready = {}
        for k, base in arms:
            for name in (base, k):
                if name in ready or name not in files:
                    continue
                path = year.marker(name) if task == "year" else trial.marker(name, task)
                if path.exists():
                    ready[name] = path
        tested = [(k, base) for k, base in arms if k in ready and base in ready]
        if not tested:
            continue
        if task == "year":
            goal = year.other.categories(
                year.other.season.checked("teacher")[0]["teacher"]
            )
        else:
            goal = r.categories(task, trial.b.teacher(task))
        values = {}
        records = {}
        for k, path in ready.items():
            if task == "year":
                values[k] = year.other.categories(year.checked(k, files))
            else:
                values[k] = r.categories(task, trial.checked(k, task, files)[0])
            if task != "fresh":
                doc = read(path)
                if trial.digest(doc["data"]) != doc["digest"]:
                    raise ValueError("Changed action records")
                records[k] = doc["data"]
                if task == "direct":
                    openings.append(r.opening(k, records[k]))
        for k, base in tested:
            for label in labels:
                change = trial.b.compare(
                    goal[label], values[base][label], values[k][label]
                )
                rows.append(row(task, base, k, label, *change))
        for parent, removed in e.PARENTS.items():
            k = parent + "-joint11"
            if k in records and removed in records:
                checks.append(
                    row(task, k, removed, *differences(records[k], records[removed]))
                )
    if not rows:
        return []
    lines = [
        "### Can retaining feed-forward 11 recover complete searches?",
        "",
        "The [physical controls](ACTIVATIONS.md#which-part-of-block-11-keeps-the-student-using-tools) zero attention, the feed-forward output or both (joint11) at original block 11, keeping the parent’s size. Repeat uses all blocks. Omit6 starts without block 6. Offset files instead remove sublayers and compare against whole-block cuts at equal size. Only offset1 and offset2 specifically target the loss of feed-forward 11.",
        "",
        "Direct covers two offline catalogs. Year requires both wordings of a second evidence year. Each allows 24 tokens per action. Fresh scores both members of each unaided pair or an interactive win with 768 tokens per turn. These panels have been used before. Gains and losses compare successes case by case against the named control. Kept and missed partition the teacher’s successes. The final columns restrict gains and losses to that same teacher set.",
        "",
        "| Panel | Control | Edit | Capability | Cases | Control solved | Edit solved | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "These are opening actions over all 240 direct cases, including the 48 with all evidence supplied. A legal request can choose the wrong source or argument.",
        "",
        "| File | Cutoff | Invalid | Database | Web | Answer |",
        "|---|---:|---:|---:|---:|---:|",
        *openings,
        "",
    ]
    if checks:
        lines.extend(
            [
                "The final check compares all recorded actions and answers for each case with both matrices disabled and the corresponding block physically deleted. Zero differences means agreement on the tested records. Direct uses two catalogs and Year uses two wordings.",
                "",
                "| Panel | Both disabled | Deleted | Differences A | Differences B |",
                "|---|---|---|---:|---:|",
                *checks,
                "",
            ]
        )
    return lines


def report(files):
    if not e.DONE.exists():
        return []
    records = {**files, **e.config()["sources"]}
    return [*timing_report(), *layouts(records), *decisions(records)]
