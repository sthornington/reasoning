"""Report paired capabilities separately for a lifted update on an intact base."""

import card_order_report as orders
import lift_cpu as cpu
import lift_intact as l
import lift_repair as repair
from followups import row
from width_study import read

t = cpu.t
LABELS = {
    "teacher": "120B teacher",
    l.RECIPIENT: "Intact",
    l.DONOR: "Cut",
    "guard-strong": "Cut, mapped",
    "guard-random": "Cut, random sites",
    **l.FILES,
    **repair.FILES,
    **orders.f.FILES,
}


def measures(rows, expected):
    catalog = read(t.x.h.SNAPSHOT)
    first, complete, reading = set(), set(), set()
    for q, rep in zip(t.panel(), rows, strict=True):
        if q["uid"] != rep["uid"]:
            raise ValueError("Changed order")
        val = t.e.score(q, rep["actions"], catalog, t.e.pr.MODES["direct"], t.book)
        if q["need"] == "read":
            if val["minimal"]:
                reading.add(q["uid"])
        else:
            if val["first"]:
                first.add(q["uid"])
            if val["minimal"]:
                complete.add(q["uid"])
    if not complete <= first or [len(first), len(complete), len(reading)] != [
        expected["first"],
        len(expected["tools"]),
        expected["read"],
    ]:
        raise ValueError("Unexpected decision counts")
    return first, complete, reading


def retention(gold, base, student):
    return (
        len(student),
        len(gold & student),
        len(gold - student),
        len(base - student),
        len((student - base) & gold),
        len(student - base - gold),
    )


def tool_results(teacher, available):
    import state_tools as tools

    gold = measures(read(t.marker("teacher", "direct"))["rows"], teacher)
    results = {}
    for k in LABELS:
        if k in available:
            rows = read(tools.marker(k, "direct"))["data"]["rows"]
            results[k] = measures(rows, available[k][0])
    return gold, results


def report(teacher, available):
    import lift_cards

    if not l.DONE.exists():
        return []
    cfg = l.config()
    edits = l.checked()
    size = edits["lift-mapped"]["bytes"]
    gold, results = tool_results(teacher, available)
    base = results[l.RECIPIENT]
    lines = [
        "## Can the intact student inherit tool use from the cut?",
        "",
        "We [put an adapter back into its original channel positions](ACTIVATIONS.md#can-a-learned-tool-update-run-on-the-intact-model) in the intact quantized model. The cut learned from short calculations and checked teacher decisions. The mapped version also trained on mismatched evidence at four sites. Random sites changes those sites in the earlier fit. Shuffled retains the coefficients but breaks the channel mapping. Half scales the mapped update. All versions keep their adapter active for every request.",
        "",
        f"The intact base stores {cfg['base_parameters']:,} parameters, including padding, in {cfg['base_bytes']:,} bytes. Each lifted adapter stores {cfg['adapter_parameters']:,} parameters in {size:,} bytes. Together they occupy {cfg['base_bytes'] + size:,} bytes. Restoring the base increases deployment size relative to the cut. Each file is evaluated independently.",
        "",
        "The 120B teacher starts correctly on 54 of 72 catalog questions, completes 27, and solves 18 of 24 reading controls. These are reused development tasks. The controls supply the evidence and require no lookup. The GPU rows use the same 24-token policy per call as the earlier catalog comparison. Each pair of counts in the table gives successes and teacher successes retained.",
        "",
        "| GPU file | Start /72 | Complete /72 | Reading /24 |",
        "|---|---:|---:|---:|",
    ]
    for k, sets in results.items():
        lines.append(
            row(
                LABELS[k],
                *(f"{len(a)} / {len(a & b)}" for a, b in zip(sets, gold, strict=True)),
            )
        )
    lines += [
        "",
        "### How many previous successes survive each tool edit?",
        "",
        "Count all 72 autonomous decisions and the 24 reading controls separately. Recovered counts teacher successes the intact base missed. Other gains count successes outside both references. Losses can overlap.",
        "",
        "| File | Test | Correct | Teacher kept | Teacher lost | Intact lost | Recovered | Other gains |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, sets in results.items():
        for n, name in ((1, "Tools"), (2, "Reading")):
            lines.append(row(LABELS[k], name, *retention(gold[n], base[n], sets[n])))
    cpu_results = {}
    for k in cpu.ARMS:
        if cpu.marker(k).exists():
            item = read(cpu.marker(k))["data"]
            cpu_results[k] = measures(item["rows"], cpu.checked(k)), item["seconds"]
    if cpu_results:
        lines += [
            "",
            "### Does the CPU run agree with the GPU run?",
            "",
            "The CPU check uses the same prompts and tools with four slots and eight threads. Seconds cover model calls on a shared GB10. Concurrent workloads affect these timings. Agreement counts individual questions with matching success or failure across runtimes. A dash means the GPU result is pending. A CPU win is counted only in this table.",
            "",
            "| CPU file | Start /72 | Complete /72 | Teacher kept /27 | Reading /24 | Teacher reading kept /18 | Tool agreement /72 | Reading agreement /24 | Seconds |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, (sets, seconds) in cpu_results.items():
            agree = [
                n - len(sets[i] ^ results[k][i]) if k in results else "–"
                for i, n in ((1, 72), (2, 24))
            ]
            lines.append(
                row(
                    LABELS[k],
                    len(sets[0]),
                    len(sets[1]),
                    len(sets[1] & gold[1]),
                    len(sets[2]),
                    len(sets[2] & gold[2]),
                    *agree,
                    f"{seconds:.1f}",
                )
            )
        if all(k in results and k in cpu_results for k in cpu.ORIGINAL):
            mapped, original = cpu.ORIGINAL
            gpu = results[mapped]
            other = cpu_results[mapped][0]
            common = gpu[1] & other[1]
            shared_losses = (base[2] - gpu[2]) & (
                cpu_results[original][0][2] - other[2]
            )
            lines += [
                "",
                f"The lifted adapter completed the same {len(common)} catalog decisions on both devices. The teacher solved {len(common & gold[1])} of those. The update lost {len(shared_losses)} of the same previously correct reading controls on both devices. These comparisons rerun the same evidence and questions.",
            ]
    return (
        [*lines, ""]
        + repair.report()
        + lift_cards.report()
        + orders.report(teacher, available)
    )


def reasoning(stats):
    import work_preserve

    if not any(k in stats for k in (*l.FILES, *orders.f.FILES)):
        return []
    lines = [
        "### Can a lifted adapter keep the intact model's reasoning and games?",
        "",
        "The files use the same 768-token policy with the same adapter active throughout, including the games. Lost counts successes dropped from that reference. Recovered counts teacher wins the intact model missed. Other gains count successes outside both references.",
        "",
        "| File | Test | Correct | Teacher kept | Teacher lost | Intact lost | Recovered | Other gains |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, label in LABELS.items():
        if k == "teacher" or k not in stats:
            continue
        for n, name in ((0, "Pairs /112"), (1, "Games /24")):
            lines.append(
                row(
                    label,
                    name,
                    *retention(stats["teacher"][n], stats[l.RECIPIENT][n], stats[k][n]),
                )
            )
    return [*lines, ""] + work_preserve.reasoning(stats)
