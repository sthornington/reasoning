"""Count how autonomous repairs change partial and complete paired decisions."""

from dataclasses import dataclass
from fractions import Fraction

import layer_reserve as z
import work_repeat as r
import writer_effect as e
from followups import row
from width_study import read


@dataclass(frozen=True)
class Pair:
    skill: str
    right: int
    both: bool
    stops: tuple[str, str]


def extract(data, qs, expected):
    rows = data["rows"]
    if [x["uid"] for x in rows] != [q.uid for q in qs]:
        raise ValueError("Changed presentation order")
    z.completion(data)
    states = [s for _, items in data["calls"] for _, s in items][: len(rows)]
    pairs = {}
    for i in range(0, len(rows), 2):
        a, b = qs[i : i + 2]
        key = a.uid.rsplit("-", 1)[0]
        if (
            key in pairs
            or b.uid.rsplit("-", 1)[0] != key
            or a.domain != b.domain
            or a.answer.casefold() == b.answer.casefold()
        ):
            raise ValueError("Inconsistent decision pair")
        entries = rows[i : i + 2]
        pairs[key] = Pair(
            a.domain,
            sum(v["correct"] for v in entries),
            all(v["done"] and v["pred"].strip() for v in entries),
            tuple(states[i : i + 2]),
        )
    if {k for k, v in pairs.items() if v.right == 2} != expected:
        raise ValueError("Inconsistent paired outcomes")
    return pairs


def matched(cells):
    """Weight the within-skill risk differences by n0*n1/(n0+n1)."""
    numerator = denominator = Fraction()
    skills = pairs = 0
    for (x, n), (y, m) in cells:
        if not 0 <= x <= n or not 0 <= y <= m:
            raise ValueError("Invalid recovery counts")
        if n and m:
            skills += 1
            pairs += n + m
            numerator += Fraction(y * n - x * m, n + m)
            denominator += Fraction(n * m, n + m)
    return skills, pairs, float(numerator / denominator) if denominator else None


def effects(teacher, intact, before, after):
    if (
        set(before) != set(after)
        or not teacher <= set(before)
        or any(before[i].skill != after[i].skill for i in teacher)
    ):
        raise ValueError("Different tasks")
    zero, one, full = [{i for i in teacher if before[i].right == j} for j in range(3)]
    solved = {i for i in teacher if after[i].right == 2}
    gained, lost = solved - full, full - solved

    def cell(keys):
        return len(keys & solved), len(keys)

    def details(keys):
        return [
            len(keys),
            len(keys & intact),
            sum(before[i].both and after[i].both for i in keys),
            sum(before[i].stops == after[i].stops for i in keys),
        ]

    skills = {before[i].skill for i in teacher}
    groups = [{i for i in teacher if before[i].skill == s} for s in skills]
    overlap = matched([(cell(zero & g), cell(one & g)) for g in groups])
    return (
        cell(one),
        cell(zero),
        overlap,
        details(gained),
        details(lost),
        sum(after[i].right == 0 for i in lost),
    )


def agreement(teacher, cut, plain, positive):
    if not teacher <= cut.keys() & plain.keys() & positive.keys():
        raise ValueError("Incomplete control")
    rows = []
    for t in (0, 1, 2):
        keys = {i for i in teacher if cut[i].right == t}
        a = {i for i in keys if plain[i].right == 2}
        b = {i for i in keys if positive[i].right == 2}
        rows.append(
            [t, len(keys), len(a & b), len(a - b), len(b - a), len(keys - a - b)]
        )
    return rows


def report():
    totals, shifts, shared = [], [], []
    for panel, bench, qs in (("Main", z, z.live.fresh()), ("Repeat", r, r.panel()[0])):
        if not all(bench.marker(k).exists() for k in ("teacher", z.t.INTACT)):
            continue

        def solved(k, bench=bench):
            result = bench.checked(k)
            return result[0] if bench is z else result["pairs"]

        teacher, intact = solved("teacher"), solved(z.t.INTACT)
        for n, width in e.t.WIDTHS.items():
            base = e.w.pg.base(n)
            if not bench.marker(base).exists():
                continue
            cut = extract(read(bench.marker(base)), qs, solved(base))
            for name, (plain, key, *_) in e.files(n).items():
                if not bench.marker(key).exists():
                    continue
                target = extract(read(bench.marker(key)), qs, solved(key))
                label = [panel, width, name]
                controls = {"Cut": cut}
                if bench.marker(plain).exists():
                    original = extract(read(bench.marker(plain)), qs, solved(plain))
                    controls["Ordinary"] = original
                    for line in agreement(teacher, cut, original, target):
                        shared.append(row(*label, *line))
                for baseline, source in controls.items():
                    one, zero, (skills, pairs, delta), gain, loss, wiped = effects(
                        teacher, intact, source, target
                    )
                    totals.append(
                        row(
                            *label,
                            baseline,
                            f"{one[0]}/{one[1]}",
                            f"{zero[0]}/{zero[1]}",
                            skills,
                            pairs,
                            "–" if delta is None else f"{100 * delta:+.1f}",
                        )
                    )
                    shifts.append(row(*label, baseline, *gain, *loss, wiped))
    if not totals:
        return []
    return [
        "### Which teacher decisions are recoverable after compression?",
        "",
        "We [froze the predictions](ACTIVATIONS.md#which-teacher-decisions-are-recoverable-after-compression) after inspecting the first 14B results at 2.69B. Consider only pairs solved by the 120B reference. One and zero count how often the response edit solves both questions after the named baseline solved one or neither. For the matched difference in percentage points we compare the rates within each skill represented in both groups. Skills and pairs describe this overlap. A positive difference favors pairs with one answer already right.",
        "",
        "| Panel | Width | Teacher | Baseline | One | Zero | Skills | Pairs | Matched difference |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "The intact column counts the changed pairs that the original 3.22B student solved. Nonempty requires finished, nonempty answers to both questions in both files. Same stop requires the same ending procedure for each question across both files. The final column counts losses where both answers became wrong.",
        "",
        "| Panel | Width | Teacher | Baseline | Gains | Intact | Nonempty | Same stop | Losses | Intact | Nonempty | Same stop | Both wrong |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *shifts,
        "",
        *(
            [
                "Holding the starting cut fixed, compare ordinary and response training on the very same problems. Both counts problems where each fit solves both questions. Rows with two correct before training measure retention. These comparisons are descriptive. Easier tasks can be easier under both procedures.",
                "",
                "| Panel | Width | Teacher | Correct before | Pairs | Both | Ordinary only | Response only | Neither |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
                *shared,
                "",
            ]
            if shared
            else []
        ),
    ]


def tools():
    import gate_trial as g

    mode = "deliberating"
    if not g.marker("teacher", mode).exists():
        return []
    ref = g.checked("teacher", mode)[0]
    if (len(ref["minimal"]), len(ref["pairs"]), len(ref["reading"])) != (117, 58, 24):
        raise ValueError("Changed reference")
    rows = []
    for n in e.t.WIDTHS:
        groups = e.files(n)
        for k in (e.w.pg.base(n), *groups["14B"], *groups["8B"]):
            if not g.marker(k, mode).exists():
                continue
            results, cost = g.checked(k, mode)
            rows.append(
                row(
                    e.t.FILES[k],
                    len(results["first"]),
                    len(results["minimal"]),
                    *e.retained(ref["minimal"], results["minimal"]),
                    len(results["correct"]),
                    *e.retained(ref["pairs"], results["pairs"]),
                    len(results["reading"]),
                    f"{sum(cost['buffers'].values()):,.1f}",
                    f"{cost['seconds']:.1f}",
                )
            )
    lines = [
        "### Can the compressed writer use its full tool budget?",
        "",
        "At 24 tokens per turn the 120B reference completed 20 of 120 minimal tool sequences. With 768 tokens it completed 117 and solved both directions of 58 out of 60 comparisons. We use the same 768-token policy for the exported students. First counts correct initial commands. Grounded allows extra calls. Reading supplies the evidence. Minimal sequences and paired decisions count the exact reference successes kept and lost.",
        "",
    ]
    if not rows:
        return lines + [
            "The first longer student runs on this catalog are pending.",
            "",
        ]
    return lines + [
        "| Export | First /120 | Minimal /120 | Kept /117 | Lost | Grounded /120 | Pairs kept /58 | Lost | Reading /24 | GPU MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
