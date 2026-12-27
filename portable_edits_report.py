"""Paired, aggregate outcomes on the fixed project panel after deployment."""

from statistics import mean, median

from compact_transfer import model, verify
from condition_report import interval, score, winner_pairs
from condition_study import SIZE, check, file, panel
from followups import row
from infer import path_for
from portable_edits import ARMS, BASE, COMPLETE, SEED, folder, validate
from width_study import read


def difference(candidate, reference):
    examples = panel("test")
    changes = [
        100
        * sum(
            (q.uid in candidate) - (q.uid in reference) for q in examples[i : i + SIZE]
        )
        / SIZE
        for i in range(0, len(examples), SIZE)
    ]
    return (
        len(reference - candidate),
        len(candidate - reference),
        f"{mean(changes):+.2f}",
        interval(changes),
    )


def results():
    if not BASE.is_dir():
        return []
    scores, costs, changes, progress = [], [], [], []
    completed = {}

    def summarize(label, rows):
        totals, claims, cuts, solved, projects = score(rows)
        flips, counts = winner_pairs("test", rows)
        scores.append(
            row(
                label,
                len(solved),
                len(projects),
                totals["seek"],
                totals["spent"],
                totals["read"],
                totals["closed"],
                len(flips),
                counts[-1],
                claims,
                cuts,
            )
        )
        return solved, flips

    def native(name, mode, title):
        path = file(name, "test", mode)
        if not path.exists():
            return None
        identity = path_for(name).name if name == "teacher" else verify(name)
        return summarize(title, check(read(path), "test", mode, identity)["rows"])

    quick = native("teacher", "direct", "120B · direct")
    long = native("teacher", "deliberating", "120B · deliberating")
    native_scores, portable = {}, {}

    def comparisons(arm, fmt, pool):
        references = [
            ("120B · deliberating", long),
            ("120B · direct", quick),
        ]
        if fmt == "Q4":
            references.append(("Same edit · BF16", native_scores.get(arm)))
        if arm != "joint":
            references.append((f"Starting student · {fmt}", pool.get("joint")))
        if arm in ("pathweak", "pathrandom"):
            references.append((f"Integrated margin · {fmt}", pool.get("path")))
        for title, ref in references:
            if ref is None:
                continue
            hits, flips = pool[arm]
            changes.append(
                row(
                    f"{ARMS[arm]} · {fmt}",
                    title,
                    *difference(hits, ref[0]),
                    len(ref[1] - flips),
                    len(flips - ref[1]),
                )
            )

    for arm, label in ARMS.items():
        original = native(model(SEED, arm), "direct", label + " · BF16")
        if original is not None:
            native_scores[arm] = original
            comparisons(arm, "BF16", native_scores)
        path = folder(arm) / "complete.json"
        if not path.is_file():
            pending = path.with_name("answers.partial")
            n = (
                len(validate(read(pending), arm, partial=True))
                if pending.is_file()
                else 0
            )
            progress.append(f"{label} {n}/384")
            continue
        state = read(path)
        rows = validate(state, arm)
        info = state["spec"]["weights"]
        completed[arm] = info
        costs.append(
            row(
                label,
                f"{info['parameters']:,}",
                f"{info['bytes']:,}",
                f"{state['peak_kib'] / 2**20:.2f}",
                sum(r["tokens"] for r in rows),
                round(1000 * median(r["seconds"] for r in rows)),
            )
        )
        portable[arm] = summarize(label + " · Q4", rows)
        comparisons(arm, "Q4", portable)
    if (
        len({x["sha256"] for x in completed.values()}) != len(completed)
        or len({(x["parameters"], x["bytes"]) for x in completed.values()}) > 1
    ):
        raise ValueError("Unmatched deployment files")
    if COMPLETE.is_file() and (progress or completed != read(COMPLETE)):
        raise ValueError("Changed CPU comparison")
    out = [
        "### Do the four exchanged blocks survive 4-bit deployment?",
        "",
        "Each edit exchanges four feed-forward blocks selected by integrated sensitivity, low sensitivity or a fixed random draw. The same 24 development projects test all four students. Each project requires 16 decisions. Students and the direct teacher have 16 tokens per decision. The deliberating teacher has 768. All prompts use supplied evidence and an offline lookup protocol.",
        "",
        "Exact counts correct responses out of 384. Complete requires all 16. Each of the four decision types, reversal pairs and stable pairs has 96 trials. Reversed requires both correct winners and citations when a measurement changes. Stable requires both correct responses when the change is irrelevant. Claims counts unsupported choices out of 192. Cut counts unfinished responses.",
        "",
        "| Model | Exact | Complete | Lookup | Abstain | Read | Read with no calls | Reversed | Stable | Claims | Cut |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
    ]
    if progress:
        out += [
            "Remaining comparisons have saved these response counts. Only finished runs contribute scores.",
            "",
            " · ".join(progress),
            "",
        ]
    if changes:
        out += [
            "Lost and gained count individual successes relative to each reference. The 95% interval resamples whole projects 2,000 times for the paired difference in percentage points. The final two columns track reversals separately. The native BF16 and Q4 comparisons also change the inference engine and hardware.",
            "",
            "| Student | Reference | Lost | Gained | Change (pp) | 95% interval | Reversals lost | Reversals gained |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *changes,
            "",
        ]
    if costs:
        out += [
            "Each Q4_K_M file runs alone in its own server with one slot and four GB10 CPU threads. Peak is server resident memory. Median wall time per response includes prompt processing with caching available. Other workloads share the machine. Mac latency is unmeasured.",
            "",
            "| Student | Parameters | File bytes | Peak GiB | Output tokens | Median ms |",
            "|---|---:|---:|---:|---:|---:|",
            *costs,
            "",
        ]
    return out
