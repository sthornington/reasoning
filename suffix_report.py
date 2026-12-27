"""Score the independent table edit at both relevant and irrelevant positions."""

from statistics import mean
from string import ascii_uppercase

from condition_report import interval
from depth_fit import FINAL, sample_name
from followups import row
from relay_report import depth_scores
from relay_study import check, panel, path
from route_suffix import ARMS, FMT, NEW, SEED, WORDS, checked, done
from width_study import read


def scores(rows):
    paired = {}
    for q, r in zip(panel(NEW), rows, strict=True):
        if r["uid"] != q.uid or (not r["done"] and r["answer"]):
            raise ValueError("Mismatched suffix response")
        i, word, v, k, j = q.uid.split("-")
        bucket = paired.setdefault((word, int(k), int(i), int(j)), {})
        bucket[int(v)] = (r["answer"], q.gold)
    results = {}
    for word in WORDS:
        correct = set()
        repeat = {5: 0, 6: 0}
        exact = {5: set(), 6: set()}
        for k in (5, 6):
            for i in range(24):
                for j in range(3):
                    pair = paired[word, k, i, j]
                    (x, a), (y, b) = pair[0], pair[1]
                    if (a == b) != (k == 5):
                        raise ValueError("Unmatched answer pair")
                    if x == a:
                        correct.add((k, i, j, 0))
                    if y == b:
                        correct.add((k, i, j, 1))
                    if x == y and x in set(ascii_uppercase):
                        repeat[k] += 1
                    if x == a and y == b:
                        exact[k].add((i, j))
        both = exact[5] & exact[6]
        sets = {i for i in range(24) if all((i, j) in both for j in range(3))}
        results[word] = {
            "correct": correct,
            "same": repeat,
            "pairs": exact,
            "both": both,
            "sets": sets,
        }
    return results


def difference(x, y):
    a, b = x["both"], y["both"]
    delta = [
        100 * sum(((i, j) in a) - ((i, j) in b) for j in range(3)) / 3
        for i in range(24)
    ]
    return (
        len(x["correct"] - y["correct"]),
        len(y["correct"] - x["correct"]),
        len(a - b),
        len(b - a),
        f"{mean(delta):+.2f}",
        interval(delta),
        len(x["sets"] - y["sets"]),
        len(y["sets"] - x["sets"]),
    )


def report():
    out = [
        "### Does the last table influence the right decisions?",
        "",
        "Change only the three outputs of step six. For each of three starts the fifth answer must stay fixed and the sixth must change. Repeat with a second phrasing. The [protocol](ACTIVATIONS.md#will-changing-the-last-table-change-only-the-right-answers) uses 24 new table sets. All 576 responses are generated without a helper.",
        "",
        "Early window uses the same training procedure at layers 4–9. The other original fits changed layers 16–21. It was added to the comparison after inspecting development scores and before testing it here. Later early-layer variants use these cases as development data. Training and alternate refer only to wording. Neither group of tables was used for fitting.",
        "",
        "Exact counts correct replies out of 288 per wording. Same counts identical single-letter replies in each pair, right or wrong. Five and Six require both answers correct at that depth. Both requires all four replies for one start. These counts are out of 72. Sets requires all three starts out of 24 sets.",
        "",
    ]
    data = {}
    totals = []
    updates = []
    costs = []
    replays = []
    files = {}
    for arm, title in [("teacher", "120B"), *ARMS.items()]:
        for fmt in ("native",) if arm == "teacher" else ("native", FMT):
            marker = done(arm, fmt)
            if not marker.is_file():
                continue
            record = read(marker)
            for (split, mode), rows in checked(arm, fmt).items():
                if split == FINAL:
                    export = record["spec"]["weights"]
                    native = read(
                        path(sample_name(SEED, arm, "plain"), FINAL, "direct")
                    )
                    ref = depth_scores(
                        check(native, export["source"], FINAL, "direct"), FINAL
                    )
                    q4 = depth_scores(rows, FINAL)
                    for stage in ref:
                        x, y = q4[stage][0], ref[stage][0]
                        replays.append(
                            row(title, stage, len(y), len(x), len(y - x), len(x - y))
                        )
                    buffers = record["buffers"]
                    t = record["seconds"]
                    files[arm] = export
                    costs.append(
                        row(
                            title,
                            f"{export['parameters']:,}",
                            f"{export['bytes']:,}",
                            *(f"{buffers[k]:.1f}" for k in ("model", "KV", "compute")),
                            f"{1000 * t / 864:.1f}" if t is not None else "–",
                        )
                    )
                    continue
                suffix = (
                    mode if arm == "teacher" else ("BF16" if fmt == "native" else "Q4")
                )
                label = title + " · " + suffix
                data[arm, suffix] = scores(rows)
                for word, d in data[arm, suffix].items():
                    totals.append(
                        row(
                            label,
                            word,
                            len(d["correct"]),
                            d["same"][5],
                            len(d["pairs"][5]),
                            d["same"][6],
                            len(d["pairs"][6]),
                            len(d["both"]),
                            len(d["sets"]),
                        )
                    )
    if (
        len({m["sha256"] for m in files.values()}) != len(files)
        or len({(m["bytes"], m["parameters"]) for m in files.values()}) > 1
    ):
        raise ValueError("Unmatched standalone files")
    for (arm, fmt), values in data.items():
        if arm == "teacher":
            continue
        model = ARMS[arm] + " · " + fmt
        references = [("teacher", "deliberating"), ("teacher", "direct")]
        if fmt == "Q4":
            references.append((arm, "BF16"))
        if arm != "base":
            references.append(("base", fmt))
        if arm in ("weak", "shift", "permuted"):
            references.append(("mapped", fmt))
        if arm in ("weakshift", "weakpermuted", "weakquick"):
            references.append(("weak", fmt))
        if arm == "weakshift":
            references.extend([("shift", fmt), ("weakpermuted", fmt)])
        if arm == "weakpermuted":
            references.append(("permuted", fmt))
        if arm == "shift":
            references.append(("permuted", fmt))
        for key in references:
            if key not in data:
                continue
            title = ("120B" if key[0] == "teacher" else ARMS[key[0]]) + " · " + key[1]
            for word, x in values.items():
                updates.append(row(model, title, word, *difference(x, data[key][word])))
        updates.append(
            row(
                model,
                "Same model · training",
                "alternate",
                *difference(values["alternate"], values["training"]),
            )
        )
    if not totals:
        return out + ["Waiting for the first verified comparison.", ""]
    if ("teacher", "deliberating") not in data:
        out += [
            "A matched 120B reference on this panel is pending. Scores on earlier routes do not substitute for that reference.",
            "",
        ]
    out += [
        "| Model | Wording | Exact | Same at five | Five | Same at six | Six | Both | Sets |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "Compare each model with its reference using the same starts. The last comparison for each model changes only the wording. Net measures the change in Both as percentage points. The 95% intervals use 2,000 whole-set resamples. These are exploratory comparisons.",
        "",
        "| Model | Reference | Wording | Exact gained | Exact lost | Both gained | Both lost | Net pp | 95% interval | Sets gained | Sets lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
        *updates,
        "",
    ]
    if costs:
        out += [
            "### Do the route edits survive a smaller file?",
            "",
            "Replay the original 288 development questions, 72 per depth. Lost counts native successes missed by the Q4_K_M export. Gained counts Q4-only successes. The runtime changes with the format.",
            "",
            "| Student | Steps | Native | Q4 | Lost | Gained |",
            "|---|---:|---:|---:|---:|---:|",
            *replays,
            "",
            "The three buffer columns are GPU allocations reported by the inference engine in MiB. They exclude other process memory. Milliseconds per reply divides total generation time including prompt processing by 864 requests with 24 concurrent slots. This measures batched throughput on the GB10. Startup and conversion are excluded. Timing is omitted for resumed runs.",
            "",
            "| Student | Parameters | File bytes | Model | KV | Compute | ms per reply |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *costs,
            "",
        ]
    return out
