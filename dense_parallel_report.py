"""Full anonymous token agreement, capability, teacher overlap and deployment costs."""

from statistics import median

import dense_parallel as p
import dense_request_order_report as earlier
from followups import row
from width_study import read

b = p.b


def compare(original, shuffled, diffs):
    answers, records, games, _ = earlier.compare_calls(original, shuffled)
    gaps = [v for v in diffs if v]
    if len(gaps) < answers or len(diffs) != len(original[1]):
        raise ValueError("Invalid comparison")
    return (
        len(gaps),
        min(gaps) if gaps else "–",
        f"{median(gaps):g}" if gaps else "–",
        answers,
        records,
        games,
    )


def cost(doc):
    buffers = doc["buffers"]
    return (
        f"{sum(buffers.values()):,.2f}",
        f"{sum(z[0] for z in doc['calls']):.2f}",
        sum(n for _, batch in doc["calls"] for n, _ in batch),
    )


def report():
    ready = [a for a in b.ARMS if p.marker(a).exists()]
    if not ready:
        return []
    panel = p.h.dataset()
    draws = [
        {q.uid.rsplit("-", 1)[0] for q in panel[0][0][i : i + 112]} for i in (0, 112)
    ]
    gold = earlier.split(p.h.checked(p.h.TEACHER, panel), draws)
    skills = ("unaided", "draw 1", "draw 2", *p.h.UNAIDED, "evidence", "games")
    checks, performance, resources, edits = [], [], [], []
    families = {}
    for arm in ready:
        setup = p.layout(arm, panel)
        cfg, _, _, model, adapter = setup
        plan = cfg["plans"][b.FIRST]
        if p.checksum(model) != plan["model"] or p.checksum(adapter) != plan["adapter"]:
            raise ValueError("Different deployment")
        native, data = p.checked(arm, setup=setup)
        server = {k: b.checked(arm, k, panel) for k in p.ORDERS}
        first, mixed = p.ORDERS
        changes = compare(native[first], native[mixed], data[mixed]["divergence"])
        checks.append(
            row(arm, *changes, *earlier.compare_calls(server[first], server[mixed])[:3])
        )
        for engine in ("server", "native"):
            for mode in p.ORDERS:
                record = read(b.marker(arm, mode)) if engine == "server" else data[mode]
                resources.append(
                    row(arm, engine, mode, f"{cfg['bytes']:,}", *cost(record))
                )
        for mode in (*p.ORDERS, "both"):
            if mode == "both":
                ns, sv = (
                    {key: ds[first][0][key] & ds[mixed][0][key] for key in ds[first][0]}
                    for ds in (native, server)
                )
            else:
                ns, sv = native[mode][0], server[mode][0]
            families[arm, mode] = earlier.split(ns, draws)
            baseline = earlier.split(sv, draws)
            for skill in skills:
                performance.append(
                    row(
                        arm,
                        mode,
                        skill,
                        *earlier.change(
                            gold[skill], baseline[skill], families[arm, mode][skill]
                        ),
                    )
                )
    if len(ready) == 2:
        for mode in (*p.ORDERS, "both"):
            for skill in skills:
                edits.append(
                    row(
                        mode,
                        skill,
                        *earlier.change(
                            gold[skill], *(families[a, mode][skill] for a in b.ARMS)
                        ),
                    )
                )
    lines = [
        "### Does the separate prompt runner stabilize autonomous reasoning?",
        "",
        "The [autonomous check](ACTIVATIONS.md#does-separating-prompt-processing-stabilize-full-autonomous-answers) compares the same weights and tokenized inputs in the two request orders. Native reads prompts individually, clears caches between groups and maintains 12 decoding lanes with padding for finished lanes. It uses its own generated tokens throughout. The original server also differs in scheduling, cache reuse and controller implementation.",
        "",
        "Paths counts questions whose token sequence or stopping choice differed between orders. First is the earliest such position and Median is the median first difference among affected questions. The runner compares the sequences in memory only. Answers counts changes in the normalized final response or completion status. Records also counts changes in length, exact text or stopping state. Games counts changes to recorded moves, outcomes or final responses. The server has no stored work for this comparison.",
        "",
        "| File | Paths /224 | First | Median | Answers /224 | Records /224 | Games /24 | Server answers | Server records | Server games |",
        "|---|" + "---:|" * 9,
        *checks,
        "",
        "All runs had 768 tokens per turn. The cumulative CUDA allocations cover model, adapter, cache and compute buffers. They exclude host memory and do not measure peak process memory. Seconds cover generation calls including game turns and exclude loading. Tokens counts the charged response budget used, including a forced boundary when applicable and excluding ignored padding. Different outputs and lengths affect timing.",
        "",
        "| File | Runtime | Order | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---|" + "---:|" * 4,
        *resources,
        "",
        "First and Mixed use the original and shuffled orders. Both requires success in both. Compare the server with the native runner on each file. Kept and Missed partition the 120B teacher's successes by the native result. Gained and Lost count changes among teacher successes. Changed includes all cases with a different success status. Unaided has 96 pairs in two draws of 48. Individual skills and evidence each have 16 pairs. Games has 24 trials.",
        "",
        "| File | Order | Test | Server | Native | Teacher | Kept | Missed | Gained | Lost | Changed |",
        "|---|---|---|" + "---:|" * 8,
        *performance,
        "",
    ]
    if edits:
        lines.extend(
            [
                "Within the native runner compare the selective four-row edit (Joint) against Dual. The same labels now describe the effect of editing. These questions were reused from development.",
                "",
                "| Order | Test | Dual | Joint | Teacher | Kept | Missed | Gained | Lost | Changed |",
                "|---|---|" + "---:|" * 8,
                *edits,
                "",
            ]
        )
    return lines
