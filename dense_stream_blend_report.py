"""Cross-check the common coordinates of the six physical blends at final readout."""

import math
from array import array

import dense_stream_blend_trial as trial
from followups import row
from width_study import read

b, p, c = trial.b, trial.p, trial.c
T = trial.TOOLS
BASE = b.audit.BASE


def common(v, omit):
    if len(v) not in (p.FULL, p.WIDTH) or len(set(omit)) * b.CUT != len(v) - 2560:
        raise ValueError("Unexpected residual dimensions")
    out = array("f")
    for j in range(len(v) // b.CUT):
        if j not in omit:
            out.extend(v[j * b.CUT : (j + 1) * b.CUT])
    if len(out) != 2560 or not all(map(math.isfinite, out)):
        raise ValueError("Changed common coordinates")
    return out


def vectors(file, width, stride, omit):
    out = []
    with file.open("rb") as f:
        for j in range(b.FIT, b.path.N):
            f.seek(j * stride + 52 * 4 * width)
            v = array("f")
            v.fromfile(f, width)
            out.append(common(v, omit))
    return out


def pairs(group):
    start = 64 * group
    if group not in range(4):
        raise ValueError("Wrong view")
    if group < 3:
        return [(i, i + 1) for i in range(start, start + 64, 2)]
    return [
        (i + a, i + d)
        for i in range(start, start + 64, 8)
        for a, d in ((0, 2), (0, 4), (3, 6), (7, 5))
    ]


def ratios(gold, obs):
    if len(obs) != len(gold) or len(gold) != 256:
        raise ValueError("Expected 256 check histories")
    result = []
    for j in range(4):
        loss = energy = 0.0
        for a, d in pairs(j):
            for u, v, y, z in zip(gold[a], gold[d], obs[a], obs[d], strict=True):
                ref = u - v
                loss += (ref - (y - z)) ** 2
                energy += ref**2
        if not (energy > 0 and math.isfinite(loss)):
            raise ValueError("Undefined drift ratio")
        result.append(loss / energy)
    return result


def test_weighting(data):
    matches, err = data[b.DRIFT]
    return all(
        matches > data[a][0] and max(err) < max(data[a][1]) for a in (b.PAIR, b.PERM)
    )


def passes(hits, control):
    return len(hits["search"]) > 103 and not control["reading"] - hits["reading"]


def overlap(scores, reference):
    results = [scores[a] for a in (b.PAIR, b.DRIFT, b.PERM)]
    shared, union = set.intersection(*results), set.union(*results)
    return len(shared), len(union), len(shared - reference), len(reference - union)


def report():
    if not trial.LOAD.is_file():
        return []
    trial.loaded()
    lines = [
        trial.START
        + " [Combine groups 4 and 11 into a single group](ACTIVATIONS.md#can-one-shared-basis-keep-useful-directions-from-two-residual-groups). The six reloaded deployments each use 2,975,287,040 parameters and 1,397,241,088 bytes including the adapter. All passed a CPU vocabulary check. Keep4 and Keep11 retain just the indicated group through the same quantization process.",
        "",
    ]
    if not trial.marker(b.DRIFT, T).exists():
        return lines
    import dense_report
    import dense_stream_stages as steps

    ref = dense_report.teacher()[1]
    old = trial.path.trials.stage(trial.CONTROL).checked(b.audit.r.STATE, T)
    actions, table, catalogs = [], [], []
    parent = trial.s.stage().checked(p.BASE, T)
    previous = steps.profile(trial.CONTROL, b.STATE)
    outcomes = {}
    c.checked()
    gold = vectors(c.BINARY, p.FULL, c.trace.STRIDE, (4, 11))
    data = {}

    def compare(a, n, file, omit):
        vals = ratios(gold, vectors(file, p.WIDTH, b.path.STRIDE, (omit,)))
        table.append(row(a, n, *(f"{v:.4f}" for v in [*vals, max(vals)])))
        data[a] = (n, vals)

    for k in b.audit.fold.LAYOUTS:
        info = b.path.checked(k, BASE)
        cut = p.EXPECTED[k]
        compare(
            f"Remove {cut}",
            info["matched"],
            b.path.marker(k, BASE).with_suffix(".bin"),
            10 if cut == 4 else 4,
        )
    for a in trial.ORDER:
        dest = trial.marker(a, T)
        if not dest.exists():
            break
        hits = trial.stage().checked(a, T)
        doc = read(dest)["data"]
        outcomes[a] = hits
        panels = steps.panels(dense_report.diagnostic(doc, hits["search"]))
        differences = []
        for label in ("A", "B"):
            delta = steps.compare(previous[label], panels[label])[0]
            differences.append(delta[5] - delta[6])
        totals = steps.compare(previous["Both"], panels["Both"])[0]
        if sum(differences) != len(hits["search"]) - len(old["search"]):
            raise ValueError("Catalog balance failed")
        catalogs.append(
            row(
                a,
                *differences,
                *totals[1:4],
                *totals[7:10],
                *(len(parent[q] - hits[q]) for q in ("search", "reading")),
            )
        )
        time = sum(doc[x]["seconds"] for x in ("first", "second"))
        values = [len(hits[q]) for q in ("search", "reading")]
        actions.append(
            row(
                a,
                *values,
                len(hits["search"] - old["search"]),
                len(old["search"] - hits["search"]),
                len(old["reading"] - hits["reading"]),
                len(ref["search"] - hits["search"]),
                len(ref["reading"] - hits["reading"]),
                f"{sum(doc['buffers'].values()):.2f}",
                f"{time:.2f}",
                "yes" if passes(hits, old) else "no",
            )
        )
        if not trial.tap(a).exists():
            break
        info = trial.recorder().checked(trial.CONTROL, a)
        compare(
            a,
            info["matched"],
            trial.tap(a).with_suffix(".bin"),
            10 if a == trial.RESTORE else 4,
        )
    lines.extend(
        [
            "Independent tasks. Gained and Lost compare with the group 4 ordinary rank-eight repair. Teacher losses count missing 120B successes. Pass requires more than 103 successful searches and retaining every reading solved by the repair. Restore replays the unmodified group 4 cut. Memory is allocated buffers and time sums generation across both catalogs.",
            "",
            "| Basis | Search | Read | Gained | Lost | Read lost | Teacher search lost | Teacher read lost | MiB | Seconds | Pass |",
            "|---|" + "---:|" * 9 + "---|",
            *actions,
            "",
            "A and B give net changes against the ordinary repair in each catalog. Openings gained and lost compare the correct first requests. Shared counts cases where both files made exactly the required requests and attempted an answer. Old and New count correct answers among those cases. The last columns count 3.25B parent successes missed.",
            "",
            "| Basis | A | B | Open | Open gained | Open lost | Shared | Old | New | Parent search lost | Parent read lost |",
            "|---|" + "---:|" * 10,
            *catalogs,
            "",
            "Final normalized changes on the 2,560 shared coordinates. Each ratio compares squared error in the change with squared change in the parent. Smaller is better. Match counts parent token agreements over 256 fixed histories.",
            "",
            "| Basis | Match | Prompt | Half | End | Tool | Worst |",
            "|---|" + "---:|" * 6,
            *table,
            "",
        ]
    )
    if trial.RESTORE in data:
        lines.extend(
            [
                "Common decisions of the three fits using paired changes, including both weighting variants. Shared and Any count successes across the three. Gained requires all three to solve a case the ordinary repair missed. Lost requires all three to miss a case the repair solved.",
                "",
                "| Skill | Shared | Any | Gained | Lost |",
                "|---|---:|---:|---:|---:|",
                *(
                    row(q, *overlap({a: h[q] for a, h in outcomes.items()}, old[q]))
                    for q in ("search", "reading")
                ),
                "",
                "Weighting by drift "
                + ("passed" if test_weighting(data) else "failed")
                + " the comparison with paired and shuffled fits. Both original action and residual replays passed.",
                "",
            ]
        )
    return lines
