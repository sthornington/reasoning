"""Paired estimates for a change in the query or one extra table in the context."""

import re
from statistics import mean, median

from condition_report import interval
from depth_fit import FINAL, sample_name, verify
from followups import row
from relay_study import check, panel, path
from route_wording import FORMATS, KINDS, STEPS, THREADS, destination, trials, validate
from width_study import SEEDS, read


def groups(items, rows):
    scores = {}
    for trial, r in zip(items, rows, strict=True):
        i, step, j, extra, kind, prompt, gold, stage, last = trial
        key = (step, kind, extra)
        group = scores.setdefault(key, {})
        if (i, j) in group:
            raise ValueError("Duplicate start in condition")
        a = r["answer"] if r["done"] else None
        edges = dict(re.findall(r"([A-Z]) -> ([A-Z])", prompt))
        route = [re.search(r"(?:Start at|Begin on) ([A-Z])\.", prompt)[1]]
        for _ in range(step):
            route.append(edges[route[-1]])
        if route[-1] != gold:
            raise ValueError("Route does not match requested step")
        group[i, j] = (
            a == gold,
            a in set(stage),
            extra and a in set(last),
            a in route[:-1],
        )
    return scores


def compare(x, y):
    if len(x) != 72 or x.keys() != y.keys():
        raise ValueError("Incomplete matched routes")
    gained = sum(x[k][0] and not y[k][0] for k in x)
    lost = sum(y[k][0] and not x[k][0] for k in x)
    diff = [100 * sum(x[i, j][0] - y[i, j][0] for j in range(3)) / 3 for i in range(24)]
    return gained, lost, f"{mean(diff):+.2f}", interval(diff)


def native():
    seed = SEEDS[0]
    fp = verify(seed, "base")["model"]
    f = path(sample_name(seed, "base", "plain"), FINAL, "direct")
    rows = check(read(f), fp, FINAL, "direct")
    baseline = {}
    for q, r in zip(panel(FINAL), rows, strict=True):
        i, step, j = map(int, q.uid.split("-")[-3:])
        if step in STEPS:
            baseline.setdefault(step, {})[i, j] = (r["done"] and r["answer"] == q.gold,)
    return baseline


def results():
    items = trials()
    ref = native() if any(destination(fmt).exists() for fmt in FORMATS) else {}
    table, effects, usage = [], [], []
    by_format = {}
    for fmt in FORMATS:
        file = destination(fmt)
        if not file.exists():
            continue
        state = read(file)
        rows = validate(state, items, fmt=fmt)
        scores = groups(items, rows)
        by_format[fmt] = scores
        usage.append(
            row(
                fmt,
                f"{state['spec']['weights']['bytes']:,}",
                f"{state['peak_kib'] / 2**20:.2f}",
                round(median(r["seconds"] for r in rows) * 1000),
                sum(r["tokens"] for r in rows),
                sum(not r["done"] for r in rows),
            )
        )
        for step in STEPS:
            for kind in KINDS:
                for extra in (False, True):
                    group = scores[step, kind, extra]
                    hit, here, tail, early = zip(*group.values(), strict=True)
                    triples = sum(
                        all(group[i, j][0] for j in range(3)) for i in range(24)
                    )
                    table.append(
                        row(
                            fmt,
                            step,
                            kind,
                            7 if extra else 6,
                            sum(here),
                            sum(hit),
                            f"{sum(here) / 3:.1f}",
                            triples,
                            sum(early),
                            sum(tail) if extra else "–",
                        )
                    )
                effects.append(
                    row(
                        fmt,
                        step,
                        f"Add table seven · {kind}",
                        *compare(scores[step, kind, True], scores[step, kind, False]),
                    )
                )
            for extra in (False, True):
                effects.append(
                    row(
                        fmt,
                        step,
                        f"New wording · {7 if extra else 6} tables",
                        *compare(
                            scores[step, "new", extra], scores[step, "original", extra]
                        ),
                    )
                )
            effects.append(
                row(
                    fmt,
                    step,
                    "CPU vs native BF16 GPU · new · six tables",
                    *compare(scores[step, "new", False], ref[step]),
                )
            )
    if not table:
        return []
    progress = []
    pending = destination("BF16").with_name("answers.partial")
    if "BF16" not in by_format and pending.is_file():
        partial = validate(read(pending), items, partial=True, fmt="BF16")
        progress = [
            f"The BF16 CPU comparison has saved {len(partial)} of {len(items)} replies. Scores appear after the full file check.",
            "",
        ]
    if len(by_format) == 2:
        for step, kind, extra in sorted(by_format["BF16"]):
            key = (step, kind, extra)
            effects.append(
                row(
                    "Q4 vs BF16",
                    step,
                    f"CPU · {kind} · {7 if extra else 6} tables",
                    *compare(by_format["Q4_K_M"][key], by_format["BF16"][key]),
                )
            )
    return [
        "### Does an extra table change the answer?",
        "",
        "For each of 24 sets, keep the maps, requested step and three starting letters fixed. Independently vary the wording and whether a seventh table follows the first six. The seventh table maps each last letter to an unused letter. It cannot change any correct answer. This is a diagnostic on the existing transfer sets, with a direct 24-token budget.",
        "",
        "At step counts answers among the three letters at the requested stage. Right requires the correct route. Shuffled gives the expected count after reassigning starts. All requires all three starts. Early means an earlier letter on the correct route. Seventh counts answers from the irrelevant final table.",
        "",
        "| CPU file | Steps | Wording | Tables | At step /72 | Right /72 | Shuffled | All /24 | Early | Seventh |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "Gains and losses count individual replies. Intervals resample whole sets 2,000 times. The GPU comparison changes the file format, engine and device together. The comparison between CPU files keeps the engine and device fixed.",
        "",
        "| CPU file | Steps | Change | Gained | Lost | Net pp | 95% interval |",
        "|---|---:|---|---:|---:|---:|---:|",
        *effects,
        "",
        f"Each file holds the 2.45B student. We checked its checksum before and after inference. Peak is the server’s peak resident memory. Median time per question includes local requests with {THREADS} CPU threads and prompt caching. These GB10 measurements overlap GPU work on the same machine. Mac performance remains unmeasured.",
        "",
        "| CPU file | Bytes | Peak GiB | Median ms | Generated tokens | Timeouts /576 |",
        "|---|---:|---:|---:|---:|---:|",
        *usage,
        "",
        *progress,
    ]
