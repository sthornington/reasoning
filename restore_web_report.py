"""Independent web calls, paired teacher retention and the causal layer comparisons."""

import exchange_answers as e
import gate_trial as g
import month_progress as mp
import preserve_report as pr
import reconstruction_report as rr
import restore_web as w
from followups import row
from width_study import read


def effects(base, trial):
    return [f"{v:+.3f}" for v in w.compare(base, trial)]


def frequency(trial):
    missing = trial["start"][::2]
    seen = trial["start"][1::2]
    return [
        sum(missing),
        sum(seen),
        sum(a and not b for a, b in zip(missing, seen, strict=True)),
    ]


def outcomes(cases, records, starts):
    """Compare the probe and deployment on exactly the same missing observations."""
    paired = {}
    for case, record in zip(cases, records, strict=True):
        if case["uid"] != record["uid"]:
            raise ValueError("Out-of-order action")
        if case["condition"] == "card":
            key = (case["name"], case["above"])
            if key in paired:
                raise ValueError("Duplicate missing measurement")
            paired[key] = (case["month"], record["actions"][0][:2])
    flags = []
    for (month, (action, argument)), prediction in zip(
        [paired[k] for k in sorted(paired)], starts[::2], strict=True
    ):
        web = action == "web"
        flags.append(
            (
                prediction,
                web,
                prediction and web,
                prediction and action == "invalid",
                web and argument == month,
            )
        )
    return [sum(v) for v in zip(*flags, strict=True)]


def deployment(keys, files):
    records = []
    for k in keys:
        path = g.marker(k, "direct")
        if path.exists():
            score, _ = g.checked(k, "direct")
            cases = g.panel()
            commands = outcomes(
                cases, read(path)["data"]["rows"], files[k]["test"]["start"]
            )
            final = sum(v[1] == "card" for v in score["minimal"])
            if len(cases) != 144 or commands[-1] != sum(
                v[1] == "card" for v in score["first"]
            ):
                raise ValueError("Different card queries")
            records.append(row(w.t.FILES[k], *commands, final))
    return records


def paired(keys):
    if not e.marker(w.FIT).exists():
        return []
    data = {w.t.FILES[k]: rr.small(k) for k in keys if e.marker(k).exists()}
    groups, hits = rr.matched(rr.small("teacher"), data)
    base = hits[w.t.FILES[w.FIT]]
    return [
        row(label, *rr.comparison(groups, base, current))
        for label, current in hits.items()
    ]


def reverse_retention():
    rows = []
    reverse = w.FILES[-1]
    for panel, bench in {"premise": e, **rr.ua.PANELS}.items():
        if not bench.marker(reverse).exists():
            continue
        teacher = rr.get(bench, panel, "teacher")
        trials = {
            k: rr.get(bench, panel, k)
            for k in (w.RAW, w.FIT, reverse)
            if bench.marker(k).exists()
        }
        groups, hits = rr.matched(teacher, trials)
        for k in (w.RAW, w.FIT):
            if k in hits:
                rows.append(
                    row(
                        panel.capitalize(),
                        w.t.FILES[k],
                        *rr.comparison(groups, hits[k], hits[reverse]),
                    )
                )
    return rows


def report():
    if not w.DONE.exists():
        return []
    cfg, data = w.verified()
    a, b = data["discover"], data["repeat"]
    table = []
    selected, quiet = w.select(a)
    for kind, group in (("Selected", selected), ("Quiet", quiet)):
        for i in group:
            v = b["layers"][str(i)]
            table.append(
                row(
                    kind,
                    i,
                    *effects(a["base"], a["layers"][str(i)]["all"]),
                    *effects(b["base"], v["all"]),
                    *effects(b["base"], v["last"]),
                )
            )
    files = data["files"]
    joins = []
    keys = (w.FIT, w.RAW, *w.FILES)
    for k in keys:
        info = files[k]
        base = info.get("base", k)
        changed = info["test"]
        joins.append(
            row(
                w.t.FILES[k],
                ", ".join(map(str, info.get("layers", []))) or "–",
                *effects(files[base]["test"], changed),
                *frequency(changed),
                f"{w.x.error(data, info['losses']):.5f}",
            )
        )
    tools, costs = mp.comparisons(w.FIT, keys)
    out = [
        "### Where did refitting lose the decision to search?",
        "",
        f"The [layer test](ACTIVATIONS.md#where-did-refitting-lose-the-decision-to-search) keeps {cfg['parameters']:,} parameters and {cfg['bytes']:,} bytes. Each physical edit copies four packed output matrices. All other bytes must stay fixed. The reloaded weights must reproduce the activation intervention on the tool prompts and the premise pairs.",
        "",
        "Each of 24 questions appears with a missing measurement and again with that measurement supplied. Missing and Seen are the changes in the web start margin relative to the recipient. Score subtracts any positive change on Seen from the change on Missing. A web start can be just the first letter of the command. The complete search results below test the deployed files.",
        "",
        "We choose one layer per depth range on the training catalog. The quiet control has the smallest remaining absolute score. Repeat uses separate names and months. Last replaces only the final prompt position on Repeat.",
        "",
        "| Group | Layer | Missing | Seen | Score | Repeat missing | Repeat seen | Repeat score | Last missing | Last seen | Last score |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "The selected and quiet edits start from the fitted individual ranking. The reverse edit starts from the same channels without refitting. Changes refer to each file's starting point. The two unedited files have zero change by definition. The three start counts refer to the independent catalog. Selective counts pairs with a web start only when needed. Premise error measures the 32-pair internal response relative to the intact student.",
        "",
        "| File | Layers | Missing | Seen | Score | Missing starts /24 | Seen starts /24 | Selective /24 | Premise error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *joins,
        "",
        "On the 24 missing observations, compare the first-token prediction in the activation test with a full action from the reloaded model under the 24-token policy. Overlap counts a predicted web start and a parsed web call on the same question. Invalid counts predicted web starts followed by an invalid action. The two runs use different inference engines.",
        "",
        "| File | Predicted start | Web call | Overlap | Invalid | Correct month | Completed search |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *deployment(keys, files),
        "",
        "For the complete decisions below, all gains and losses use the fitted individual ranking as the common baseline. The premise test counts the 120B teacher's 31 successes. The interval resamples complete pairs within skill.",
        "",
        "| File | Fit kept | File kept | Both | Gained | Lost | Net | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *paired(keys),
        "",
        "The reverse exchange fits only four layers. The next table compares it with both the unfitted and fully fitted files on the same teacher successes.",
        "",
        "| Panel | Baseline | Baseline kept | Four fitted | Both | Gained | Lost | Net | 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *reverse_retention(),
        "",
        "The independent catalog has 120 searches and 24 reading controls. The first five counts describe the first action. Right counts correct first calls. Done requires a correct answer after the shortest valid sequence of calls. Both variants must succeed for a complete pair.",
        "",
        "| Tokens | File | Web | Database | Answer | Invalid | Cutoff | Right | Done | Pairs /60 | Reading /24 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *pr.actions(["teacher", *keys]),
        "",
        "Kept and missed refer to the teacher's successes. All lost includes any lost success of the fitted student, even when the teacher missed it.",
        "",
        "| Panel | File | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *tools,
        "",
        "| Panel | File | Runtime buffers MiB | Total batch seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]
    return out
