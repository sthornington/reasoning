"""Aggregate results for channel ordering, including matched deployment controls."""

from statistics import mean, median

import channel_order as channel
import interchange as task
import interchange_export as earlier
import order_deploy as deploy
import order_storage as storage
import order_transfer as fresh
import route_interactive as tool
from condition_report import interval
from followups import row, wins
from interchange_report import sets
from precision_trial import count_routes
from reasoning_guard import validate
from skills_probe import digest
from width_study import read


def mapping(data):
    order = channel.rank(**data["scores"])
    targets = set(order["contrast"][: channel.SIZE])
    lines = []
    for k in channel.SELECTION:
        columns = (
            order["contrast"][-channel.SIZE :]
            if k == "quiet"
            else order[k][: channel.SIZE]
        )
        effects = data["effects"][k]
        title = "Smallest interaction" if k == "quiet" else channel.ARMS[k]
        lines.append(
            row(
                title,
                len(targets.intersection(columns)),
                *(f"{mean(z):+.4f}" for z in zip(*effects, strict=True)),
                interval([x[2] for x in effects]),
            )
        )
    return [
        "## Can reordering channels protect reasoning during compression?",
        "",
        "We used the 2.45B student trained on 14B scores and the allowed options. We ranked 3,072 residual channels on 18 development groups. The interaction score measures whether changing one digit moves a channel differently when the digit matters. Energy measures the mean squared activation. Both scores use the last prompt token and weight each of 52 normalization sites equally.",
        "",
        "On 36 separate groups we exchanged the indicated 256 channels at both normalization outputs in each of layers 13 to 15, at the last position only. Overlap counts channels shared with the top interaction set. The last three numeric columns are shifts in the option margin in logits. Positive differences favor changing the decision only when the digit matters. Intervals resample whole groups 2,000 times.",
        "",
        "| Selection | Overlap /256 | Reversal | Stable | Difference | 95% interval |",
        "|---|---:|---:|---:|---:|---|",
        *lines,
        "",
        "For deployment we sorted the entire residual stream and changed the embedding, normalization scales and all projections that read or write the stream. Attention heads and feed-forward units kept their original order. The random control breaks up the same quantization blocks. The intact control permutes whole 256-channel blocks. A permutation costs no extra parameters. Each inverse restored every original weight after reload. The order of floating-point sums can still change the result. The final column below measures the largest absolute margin change on 24 native BF16 probe questions.",
        "",
        "| Order | Parameters | Largest change |",
        "|---|---:|---:|",
        *[
            row(
                channel.ARMS[k],
                f"{read(channel.LAB / channel.name(k) / 'export.json')['parameters']:,}",
                f"{data['exports'][k]['max_margin_drift']:.4f}",
            )
            for k in channel.ARMS
        ],
        "",
    ]


def storage_report(data):
    rows = []
    for k, title in deploy.TITLES.items():
        if storage.marker(k).is_file():
            check = read(storage.marker(k))
            overall, top = storage.check(k, data, check)
            rows.append(
                row(
                    title,
                    f"{overall:.3f}",
                    f"{top:.3f}",
                    "131" if check["checked_input"] else "–",
                )
            )
    if not rows:
        return []
    return [
        "### Did the Q4 blocks themselves change?",
        "",
        "We reversed the coordinate order for inspection. Every listed file passed exact checks on 53 normalization vectors and 52 projection outputs. For orders that kept quantization blocks together we also compared every packed byte in the other 131 tensors. A dash means that the ordering splits blocks, so that comparison does not apply.",
        "",
        "We decoded the same 32 sampled rows from each of the 131 input matrices, including the embedding. Error is the norm of the difference from the initial BF16 values divided by their norm, as a percentage. The last error column restricts the measurement to the top 256 channels by interaction. Neither measurement scores answers.",
        "",
        "| Order | Error, all channels (%) | Error, top 256 (%) | Inputs matching exactly /131 |",
        "|---|---:|---:|---:|",
        *rows,
        "",
    ]


def difference(before, after):
    indices = set(range(fresh.COUNT))
    if not before <= indices or not after <= indices:
        raise ValueError("Outside new panel")
    effects = [100 * (int(i in after) - int(i in before)) for i in range(fresh.COUNT)]
    return (
        len(after & before),
        len(before - after),
        len(after - before),
        f"{mean(effects):+.2f}",
        interval(effects) if before != after else "No differences observed",
    )


def responses(results):
    new = []
    for arm, fmt in results:
        if fmt == deploy.FMT and arm == "parent":
            a = read(earlier.done("mass"))["answers"]
            b = results[arm, fmt][0]["answers"]
            count = sum(x != y for x, y in zip(a, b, strict=True))
            new.append(
                f"Repeating the original Q4 run changed {count} of 1,024 replies, counting text, token count and completion status."
            )
    rows = []
    for name in channel.ARMS:
        counts = []
        for fmt in deploy.FORMATS:
            if (name, fmt) not in results or ("parent", fmt) not in results:
                counts.extend(("–", "–"))
                continue
            source = results["parent", fmt][0]
            changed = results[name, fmt][0]
            for k in ("answers", "fresh"):
                counts.append(
                    sum(x != y for x, y in zip(source[k], changed[k], strict=True))
                )
        if set(counts) != {"–"}:
            rows.append(row(deploy.TITLES[name], *counts))
    if rows:
        new += [
            "",
            "Count replies differing from the original order at the same precision. An intact block permutation preserves the stored quantized weights after undoing the permutation. It can still change the order in which numerical contributions are combined during inference.",
            "",
            "| Order | BF16 earlier /1024 | BF16 fresh /512 | Q4 earlier /1024 | Q4 fresh /512 |",
            "|---|---:|---:|---:|---:|",
            *rows,
        ]
    return new


def breakdown(answers):
    valid, right = task.hits(answers, fresh.groups())

    def both(offset):
        return {
            i
            for i in range(fresh.COUNT)
            if all(
                right[4 * j + k]
                for j in (i, i + fresh.COUNT)
                for k in (offset, offset + 1)
            )
        }

    change, stable = both(0), both(2)
    if change & stable != fresh.solved(answers):
        raise ValueError("Contrasts do not match free generation")
    return sum(valid), sum(right), len(change), len(stable), len(change & stable)


def research_rows(tested):
    if not tested or not tool.done("teacher").exists():
        return []
    cfg = tool.setup("teacher")
    teacher = tool.verify("teacher", cfg)
    if read(tool.done("teacher")) != {"plan": cfg, "results": digest(teacher)}:
        raise ValueError("Reference log changed")
    detail = []
    wordings = (
        "Original-plain",
        "Original-example",
        "Compact-plain",
        "Compact-example",
    )
    if set(wordings) != set(tool.instructions()):
        raise ValueError("Changed wording controls")

    def cells(label, run):
        for k in wordings:
            if run[k]["independent"]["digest"] != teacher[k]["independent"]["digest"]:
                raise ValueError("Mismatched evidence")
            evidence = run[k]["independent"]["rows"]
            both = sum(s["facts"] and s["web"] for s in evidence)
            solved = wins(evidence)
            detail.append(
                row(
                    label,
                    k.replace("-example", " +").replace("-plain", ""),
                    sum(s["facts"] for s in evidence),
                    both,
                    len(solved),
                    both - len(solved),
                    len(wins(evidence, paired=True)),
                    len(wins(run[k]["supplied"]["rows"])),
                )
            )
        observed = wins(run[tool.STANDARD]["independent"]["rows"])
        expected = wins(teacher[tool.STANDARD]["independent"]["rows"])
        return row(
            label,
            *(len(wins(run[k]["independent"]["rows"])) for k in wordings),
            len(observed & expected),
            len(expected - observed),
            len(observed - expected),
            len(tool.stability(run)[0]),
        )

    rows = [cells("120B direct", teacher)]
    for (arm, fmt), (_, records) in tested.items():
        if fmt == deploy.FMT:
            rows.append(cells(deploy.TITLES[arm], records[0]))
    return [
        "### Which teacher decisions survive under the same instructions?",
        "",
        "The four wordings share 24 research decisions. A plus sign indicates an example answer. Kept, missed and additional compare each Q4 file to the direct 120B rerun using the original wording with the example. All four counts decisions solved under every wording. This reference ran as part of the wording study, separately from the first tool benchmark.",
        "",
        "| Model | Original | Original + | Compact | Compact + | Kept | Missed | Additional | All four |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Catalog counts correct local lookups. Both requires the local and web records. Lost after retrieval counts attempts that obtained both records but failed to return the correct decision and citations. Pairs requires success under both opposite comparisons for one exhibit. Reading supplies all evidence from the start.",
        "",
        "| Model | Wording | Catalog /24 | Both /24 | Correct /24 | Lost after retrieval | Pairs /12 | Reading /24 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *detail,
        "",
    ]


def letter_checks():
    rows = []
    for key, title in (
        ("teacher", "120B direct"),
        ("dense", "14B donor"),
        ("middle", "8B"),
        ("student", "Unedited 3.43B"),
        ("small", "Starting 2.45B"),
    ):
        if not task.output(key).is_file():
            continue
        replies = task.checked(key)["answers"]
        valid, _ = task.hits(replies)
        by_mapping = {"X": [], "Y": []}
        for j, g in enumerate(task.groups("test")):
            if g["letters"] != "XY":
                continue
            for i, r in enumerate(g["rows"]):
                yes = "Y" if "Y = yes." in r["user"] else "X"
                by_mapping[yes].append(replies[4 * j + i][0].upper() == "N")
        fresh_valid = "–"
        if key in fresh.SOURCES and fresh.marker(key).is_file():
            extra = read(fresh.marker(key))["answers"]
            fresh_valid = sum(task.hits(extra, fresh.groups())[0])
        rows.append(
            row(
                title,
                sum(valid[:512]),
                sum(valid[512:]),
                *(f"{sum(v)} / {len(v)}" for v in by_mapping.values()),
                sum(not done for _, _, done in replies),
                fresh_valid,
            )
        )
    if not rows:
        return []
    return [
        "### Did the reference models use the requested letters?",
        "",
        "We checked this after observing different results with A/B and X/Y on identical premises. The two middle columns count replies of N on X/Y questions, split by which letter meant yes. N was never a permitted answer. The first two columns and the fresh column count valid replies, regardless of correctness. Limit counts unfinished replies on the earlier panel. The fresh panel changes both the problems and the second alphabet, so it cannot isolate the letter effect.",
        "",
        "| Model | A/B /512 | X/Y /512 | N when X means yes | N when Y means yes | Limit /1024 | A/B and K/L /512 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def results():
    if not channel.MAP.exists():
        return []
    data = channel.check(read(channel.MAP))
    out = mapping(data) + storage_report(data) + letter_checks()
    refs = {
        role: fresh.reference(role)
        for role in fresh.SOURCES
        if fresh.marker(role).is_file()
    }
    tested = {}
    for arm in deploy.NAMES:
        for fmt in deploy.FORMATS:
            file = deploy.marker(arm, fmt)
            if file.is_file():
                r = read(file)
                tested[arm, fmt] = (r, deploy.verify(arm, fmt, r, data))
    if not refs and not tested:
        return out
    scores = {}
    rows = []
    costs = []
    changes = []
    divisions = []

    def add(title, old, new):
        rows.append(
            row(
                title,
                len(old),
                *(
                    sum(fresh.groups()[i]["kind"] == k for i in new)
                    for k in fresh.KINDS
                ),
                len(new),
                *(
                    len(refs[k] - new) if k in refs else "–"
                    for k in ("dense", "teacher")
                ),
            )
        )

    for k, hits in refs.items():
        title = "120B direct" if k == "teacher" else "14B donor"
        divisions.append(row(title, *breakdown(read(fresh.marker(k))["answers"])))
        add(
            title,
            sets(task.checked(k)["answers"])["both"],
            hits,
        )
    for (arm, fmt), (r, (research, routes, guard)) in tested.items():
        tag = deploy.TITLES[arm] + (" · BF16" if fmt == "BF16" else " · Q4")
        info = r["spec"]["weights"]
        new = fresh.solved(r["fresh"])
        scores[arm, fmt] = new
        add(tag, sets(r["answers"])["both"], new)
        divisions.append(row(tag, *breakdown(r["fresh"])))
        _, pairs, _ = validate(guard, info["sha256"], "direct")
        costs.append(
            row(
                tag,
                f"{info['bytes']:,}",
                f"{sum(r['buffers'].values()):,.0f}",
                f"{1000 * median(r['timings']):.1f}",
                len(count_routes(routes)),
                sum(pairs.values()),
                sum(g["correct"] for g in guard["games"]),
                *(
                    len(wins(research[tool.STANDARD][m]["rows"]))
                    for m in ("independent", "supplied")
                ),
            )
        )
    for (arm, fmt), observed in scores.items():
        if fmt != deploy.FMT:
            continue
        for control in [(arm, "BF16"), ("parent", fmt), ("random", fmt)]:
            if (
                control in scores
                and control != (arm, fmt)
                and not (control[0] == "random" and arm in ("blocks", "parent"))
            ):
                changes.append(
                    row(
                        deploy.TITLES[arm],
                        deploy.TITLES[control[0]]
                        + (" · BF16" if control[1] == "BF16" else " · Q4"),
                        *difference(scores[control], observed),
                    )
                )
    out += [
        "### Do the reordered files solve fresh decisions?",
        "",
        "The development column repeats the 128 earlier groups. We added 64 groups about corrected weights and available seating, with different numbers, wording and a new second alphabet. Each group requires all eight direct replies to be correct. Missed counts fresh groups the corresponding reference solved and this model lost. Both reference models use eight tokens per reply. None of these models receives a reference answer during evaluation.",
        "",
        "| Model | Development /128 | Correction /32 | Capacity /32 | Fresh /64 | Missed 14B | Missed 120B |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Reversal counts groups with both answers correct when the premise change matters, under both alphabets. Stable counts the corresponding controls. Complete requires both. A valid reply can still be wrong.",
        "",
        "| Model | Valid /512 | Right /512 | Reversal /64 | Stable /64 | Complete /64 |",
        "|---|---:|---:|---:|---:|---:|",
        *divisions,
        "",
    ]
    if changes:
        out += [
            "For each Q4 file, compare fresh groups with the same order in BF16 and with alternative Q4 orders. Change is the paired difference in percentage points. The exploratory intervals resample the 64 groups. The two alphabets are never treated as independent.",
            "",
            "| Q4 order | Reference | Kept | Lost | Gained | Change | 95% interval |",
            "|---|---|---:|---:|---:|---:|---|",
            *changes,
            "",
        ]
    if costs:
        out += [
            "### What else changes at fixed precision?",
            "",
            "All files run in the same GGUF engine on the GB10. GPU MiB totals the model, compute and cache buffers during the decision test. Batch ms is median elapsed time for up to 24 questions. The separate reasoning and game controls use 24 tokens per turn. Tools uses independent search and Reading supplies the evidence with the same instructions.",
            "",
            "| Model | File bytes | GPU MiB | Batch ms | Routes /288 | Pairs /112 | Games /24 | Tools /24 | Reading /24 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *costs,
            "",
            *responses(tested),
            "",
        ]
    return out + research_rows(tested)
