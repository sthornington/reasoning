"""Compare physical width changes with retention in the same exported files."""

import dense_rule_deadline_report as deadline
import dense_turn_broad_report as broad
import dense_turn_pairs as pairs
import dense_width_slot_trial as t
from followups import row
from width_study import read

e, s, u, h = t.e, t.s, t.u, t.h
TITLE = "### Can the learned direction survive a cut of 2,560 channels per layer?"
PARAMS = {s.WIDE: 3245718528, s.LOCAL: 2632173568, s.CONDITIONAL: 2632173568}


def openings(k, data, native):
    e.validate(data)
    if native is not None:
        t.validate_counts(native)
    rows = []
    for name, n in e.w.SPLITS.items():
        for arm in e.ARMS:
            old, new, changes, error = data[name][arm]
            actual = native[name][arm] if native else ["–"] * 4
            rows.append(
                row(k, name, arm, n, f"{error:.6g}", old, new, changes, *actual)
            )
    return rows


def first_table():
    rows, details = [], []
    for k in e.WIDTHS:
        if not e.plan(k).exists():
            continue
        data = e.planned(k)
        details.append(
            row(
                k,
                f"{data['energy'][-1] * 100:.5f}%",
                *(f"{n:.6f}" for n in data["norms"]),
                f"{PARAMS[k]:,}",
                f"{sum(f.stat().st_size for f in s.files(k)[0]):,}",
            )
        )
        if e.result(k).exists():
            native = t.inspected(k) if t.first(k).exists() else None
            rows.extend(openings(k, e.checked(k), native))
    if not details:
        return ["The compact exports are pending.", ""]
    out = [
        "The energy share refers to the removed direction on the 672 protected histories. The correction lengths are measured after storing the factors in half precision. The size includes the adapter.",
        "",
        "| File | Share removed | Paired length | Shifted length | Parameters | Weight bytes |",
        "|---|---:|---:|---:|---:|---:|",
        *details,
        "",
    ]
    if rows:
        out.extend(
            [
                "Error is the mean squared difference from the wide direction's scalar response on the same histories, divided by its mean square on the 96 calibration openings. The first three counts use the reconstructed compact model. The final four use the native exported files. Before and after count the selected token. Changes count any different next choice. Lost counts previously selected openings lost in the native decoder.",
                "",
                "| File | Histories | Method | Cases | Error | Before | After | Changes | Native before | Native after | Native changes | Native lost |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
            ]
        )
    return out


def timing(k, arm, config, records):
    changes = sum(map(bool, records[t.b.CHANGED]["divergence"]))
    return [
        row(
            k,
            arm,
            order,
            changes,
            f"{PARAMS[k]:,}",
            f"{config['bytes']:,}",
            *broad.r.parallel.cost(records[order]),
        )
        for order in t.p.ORDERS
    ]


def costs(rows):
    return [
        "| File | Method | Order | Path changes | Parameters | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def rules():
    panel = t.ref.g.study()
    teacher = t.ref.g.teacher(panel)
    gold = pairs.cases(panel, teacher)
    reserved = deadline.m.checked(panel)[0] if deadline.m.DONE.exists() else None
    matched = pairs.cases(panel, reserved) if reserved else None
    decisions, extra = [], []
    rows, times = [], []
    for k, original in t.STUDENTS.items():
        base = None
        arms = u.ARMS if k == s.WIDE else e.ARMS
        for arm in ("original", *arms):
            if arm == "original":
                cfg, answers, records = t.ref.checked(original, panel)
            elif t.marker(k, arm, t.RULES).exists():
                cfg, answers, records = t.checked(k, arm, t.RULES, panel)
            else:
                continue
            hits = pairs.cases(panel, answers)
            if base is None:
                base = hits
            decisions.append((k + " " + arm, answers))
            for task in pairs.KEYS:
                if matched:
                    extra.append(
                        row(
                            k,
                            arm,
                            task,
                            *broad.earlier.overlap(
                                matched[task], base[task], hits[task]
                            ),
                        )
                    )
                rows.append(
                    row(
                        k,
                        arm,
                        task,
                        *broad.earlier.overlap(gold[task], base[task], hits[task]),
                    )
                )
            times.extend(timing(k, arm, cfg, records))
    lines = [
        "The four-clue comparison reuses 224 development questions. Gains and losses compare with the unedited student at each width, restricted to the ordinary teacher's successes. Count requires two answers to change together. Equivalent requires two logically identical problems to be solved. Groups require all four answers. Reordering must reproduce the entire answer path.",
        "",
        "| File | Method | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *costs(times),
    ]
    if matched:
        lines.extend(
            [
                "The same fixed student responses against the teacher with the matched answer deadline follow. Each comparison is relative to the unedited student at the same width.",
                "",
                "| File | Method | Task | Solved | Reserved teacher | Kept | Missing | Gained | Lost |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
                *extra,
                "",
                *deadline.envelopes(panel, teacher, reserved, decisions),
            ]
        )
    return lines


def tools(k, teachers):
    cases = broad.pairs
    mappings = {
        name: cases.keys(name, read(cases.g.h.x.h.SNAPSHOT)) for name in cases.TESTS
    }

    def score(hits):
        return {
            **hits,
            **{
                name + " pairs": cases.paired(group, hits[name])
                for name, group in mappings.items()
            },
        }

    base = score(h.BASE.checked(h.BASE.key(k, t.b.DUAL), t.TOOLS))
    baseline = t.v.t.replay(read(t.original(k)), "direct")
    rows, times = [], []
    reference = [score(value) for value in teachers()]
    for arm in (*e.ARMS, t.RESET):
        path = t.marker(k, arm, t.TOOLS)
        if not path.exists():
            continue
        hits = score(t.tools(k, arm))
        doc = read(path)
        changes = broad.different(baseline, t.v.t.replay(doc, "direct"))
        data = doc["data"]
        elapsed = sum(data[r]["seconds"] for r in ("first", "second"))
        times.append(
            row(
                k,
                arm,
                changes,
                f"{sum(data['buffers'].values()):,.2f}",
                f"{elapsed:.2f}",
            )
        )
        if arm != t.RESET:
            for budget, gold in zip((24, 768), reference, strict=True):
                for name, items in hits.items():
                    rows.append(
                        row(
                            k,
                            arm,
                            budget,
                            name,
                            *broad.earlier.overlap(gold[name], base[name], items),
                        )
                    )
    return [
        "These two offline catalogs use 24 tokens per student action. Changes are entire trajectories differing from the original compact file. Reopening must reproduce all actions. Gains and losses refer to the same compact baseline on each set of teacher successes.",
        "",
        "| File | Method | Changed sequences /240 | Buffers MiB | Seconds |",
        "|---|---|---:|---:|---:|",
        *times,
        "",
        "| File | Method | Teacher budget | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def compare(gold, wide, base, now):
    lost = gold & (wide - base)
    return [
        *broad.earlier.overlap(gold, base, now),
        len(lost),
        len(lost & now),
        len((wide - now) & gold),
    ]


def decisions(k):
    study = h.f.dataset()
    qs = study[0][0]
    gold = h.f.teacher(study)

    def stable(result):
        return broad.stable(result[1], result[2], qs)

    wide = stable(h.ref.checked(s.WIDE, t.b.DUAL, study))[0]
    original = h.ref.checked(k, t.b.DUAL, study)
    base = stable(original)[0]
    rows, times = [], []
    for arm in ("original", *e.ARMS):
        if arm == "original":
            outputs = original
        elif t.marker(k, arm, t.BROAD).exists():
            outputs = t.checked(k, arm, t.BROAD, study)
        else:
            continue
        hits, _, games = stable(outputs)
        for name, target in gold.items():
            rows.append(
                row(
                    k,
                    arm,
                    name,
                    *compare(target, wide[name], base[name], hits[name]),
                    games if name == "games" else "–",
                )
            )
        times.extend(timing(k, arm, outputs[0], outputs[2]))
    return [
        "Unaided questions and supplied evidence require both decisions in each pair. Unstable question paths and changed games on replay are excluded. Gains and losses use the original compact file on teacher successes. Prior loss counts successes shared by the teacher and wide Dual that the original compact model missed. Recovered counts the subset restored, and still missing compares the tested file directly with wide Dual.",
        "",
        "| File | Method | Task | Solved | Teacher | Kept | Missing | Gained | Lost | Prior loss | Recovered | Still missing | Changed games |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *costs(times),
    ]


def report(teachers):
    out = [
        TITLE,
        "",
        "The [transfer protocol](ACTIVATIONS.md#can-the-same-direction-work-after-physical-narrowing) compares two 2.63B files with their own starting points. Slice copies the input weights on surviving channels. Paired fits the remaining response from matched histories. Shifted changes the correspondence within each role and matches the length of the correction. Empty silences the weakest direction. Every active version copies the same output vector from the wider edit.",
        "",
        *first_table(),
    ]
    if any(
        t.marker(k, a, t.RULES).exists()
        for k in t.STUDENTS
        for a in (u.ARMS if k == s.WIDE else e.ARMS)
    ):
        out.extend(rules())
    for k in e.WIDTHS:
        if t.marker(k, e.FIT, t.TOOLS).exists():
            out.extend(tools(k, teachers))
        if t.marker(k, e.FIT, t.BROAD).exists():
            out.extend(decisions(k))
    return out
