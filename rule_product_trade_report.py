"""Aggregate the layer-23 exchange and independently loaded product results."""

from statistics import mean

import rule_product_copy_report as cp
import rule_product_digits as d
import rule_product_trade as t
from followups import row


def comparison(solved):
    rows = []
    for name, refs in t.CONTROLS.items():
        if name not in solved:
            continue
        for ref in refs:
            if ref not in solved:
                continue
            new, old = solved[name], solved[ref]
            rows.append(
                row(name, ref, len(new), len(old), len(new - old), len(old - new))
            )
    if not rows:
        return []
    return [
        "The deployment engine must finish all four products in each pair across two phrasings to count a success. All of these prompts supply the first digit.",
        "",
        "| File | Reference | Both /32 | Reference /32 | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def presence(values):
    matched, swapped, absent = values
    gain = t.q.contrast([matched, absent])
    other = t.q.contrast([swapped, absent])
    changes = [a - b for a, b in zip(matched[1], absent[1], strict=True)]
    return [
        f"{mean(gain):+.4f}",
        cp.interval(gain),
        f"{mean(other):+.4f}",
        changes.count(1),
        changes.count(-1),
    ]


def report():
    if not t.DONE.exists():
        return []
    data = t.checked()
    survey = data["surveys"]
    selection = data["selection"]
    singles = []
    for label, v in survey["discovery"]["singles"].items():
        i = int(label)
        origin = "kept" if i in t.g.partitions()[0] else "absent"
        rank = next((k for k, ids in selection.items() if i in ids), "—")
        singles.append(
            row(
                label,
                origin,
                rank,
                f"{mean(t.q.contrast(v[:2])):+.4f}",
                *(sum(a[1]) for a in v),
            )
        )
    bundles, effects = [], []
    for k, s in survey.items():
        for name, v in s["bundles"].items():
            gains = t.q.contrast(v[:2])
            effects.append(row(k, name, *presence(v)))
            bundles.append(
                row(
                    k,
                    name,
                    ", ".join(map(str, selection[name])),
                    f"{mean(gains):+.4f}",
                    cp.interval(gains),
                    *(sum(a[1]) for a in v),
                )
            )
    files, tests = [], []
    stable = {}
    for name in (t.PARENT, *t.ARMS):
        completed = d.checked(name) if d.marker(name).exists() else {}
        if completed:
            stable[name] = cp.stable(d.read(d.marker(name))["data"])
        if name != t.PARENT:
            rec = data["files"][name]
            ids, _ = t.g.edit(name, selection)
            retained = set(t.g.partitions()[0])
            added = sorted(set(ids) - retained)
            removed = sorted(retained - set(ids))
            files.append(
                row(
                    name,
                    ", ".join(map(str, added)) or "—",
                    ", ".join(map(str, removed)),
                    rec["widths"][t.g.SITE],
                    f"{rec['parameters']:,}",
                    f"{rec['bytes']:,}",
                    f"{rec['adapter']:,}",
                )
            )
        for k, s in survey.items():
            if name == t.PARENT:
                patch = weight = s["baseline"]
            else:
                patch = s["combinations"][name]
                weight = data["files"][name]["tests"][k]
            tests.append(
                row(
                    k, name, sum(patch[1]), sum(weight[1]), *completed.get(k, ["—"] * 3)
                )
            )
    return [
        "### Can a layer trade groups without losing arithmetic?",
        "",
        "This [layer 23 study](ACTIVATIONS.md#can-groups-inside-layer-23-trade-places-at-the-same-size) starts from Shield. The work supplies the expression and first digit. Each retained group includes its trained adapter. Each restored group uses just its original packed weights. Matched uses the contribution for the current problem, swapped borrows it from the paired problem, and absent removes it. Only the last work position changes. Difference is the matched minus swapped margin for the correct next digit over the paired alternative. The last three columns count correct next digits over the full vocabulary. A group contains 256 aligned channels. Indices start at zero.",
        "",
        "| Group | Origin | Selection | Difference | Matched /64 | Swapped /64 | Absent /64 |",
        "|---:|---|---|---:|---:|---:|---:|",
        *singles,
        "",
        "The discovery ranking fixes sets of three groups. The following interventions measure each set together. Intervals resample 32 pairs and are descriptive. The check set helped select the layer. Wording repeats its products.",
        "",
        "| Split | Selection | Groups | Difference | 95% interval | Matched /64 | Swapped /64 | Absent /64 |",
        "|---|---|---|---:|---|---:|---:|---:|",
        *bundles,
        "",
        "A large difference can come from a harmful swap. This comparison uses the absent contribution as the reference. Matched and Swapped are changes in margin from that reference. Gains and losses count individual correct next digits with the matched contribution versus leaving it out.",
        "",
        "| Split | Selection | Matched | 95% interval | Swapped | Gained | Lost |",
        "|---|---|---:|---|---:|---:|---:|",
        *effects,
        "",
        "Trade removes the three lowest ranked retained groups. Lose removes the three highest. High and Low designate the three groups brought back. Trim only drops the lowest ranked retained groups. The other 25 layers stay fixed. Totals include the adapter.",
        "",
        "| File | Added | Removed | Width | Parameters | Bytes | Adapter bytes |",
        "|---|---|---|---:|---:|---:|---:|",
        *files,
        "",
        "Patch applies the joint change at the last position. File uses the reloaded weights throughout. Runtime repeats the test in the deployment engine. Complete requires both missing digits and a number boundary. A pair needs both products. Blank results await verification.",
        "",
        "| Split | File | Patch /64 | File /64 | Runtime /64 | Complete /64 | Pairs /32 |",
        "|---|---|---:|---:|---:|---:|---:|",
        *tests,
        "",
        *comparison(stable),
    ]
