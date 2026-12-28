"""Pair card order interventions by exhibit and audit actual catalog decisions."""

import random
from statistics import mean

import card_order_fit as f
from followups import row
from width_study import read


def collapse(panels):
    # Reverse changes the inequality for each name in "changed".
    return [
        mean(pair) for pair in zip(panels["changed"], panels["reverse"], strict=True)
    ]


def contrast(a, b):
    delta = [x - y for x, y in zip(a, b, strict=True)]
    if len(delta) != 12:
        raise ValueError("Missing exhibit")
    rng = random.Random(51231)
    draws = sorted(sum(rng.choices(delta, k=12)) / 12 for _ in range(2000))
    return (
        f"{mean(delta):+.3f}",
        sum(z > 0 for z in delta),
        f"{draws[49]:+.3f} to {draws[1949]:+.3f}",
    )


def changes(data):
    return {
        variant: collapse({name: gaps[variant] for name, gaps in data["gaps"].items()})
        for variant in ("base", "strong", "random", "quiet")
    }


def interactions(records):
    lines = []
    for kind, record in records.items():
        gaps = record["gaps"]["training"]
        for k in ("strong", "quiet", "random"):
            total = sum(record["single"][i] for i in record["sites"][k])
            observed = mean(gaps["base"]) - mean(gaps[k])
            lines.append(
                row(
                    kind.title(),
                    k,
                    *(f"{v:+.3f}" for v in (total, observed, observed - total)),
                )
            )
    if not lines:
        return []
    return [
        "### Do the effects of four layers add up?",
        "",
        "On the twelve training pairs, add the reductions in the signed order gap from one layer at a time. Compare with the measured reduction when exchanging all four together. A negative remainder means the intervention reduced the signed gap less than the sum predicts. The strong sites were selected for large individual reductions on these pairs. This diagnostic cannot distinguish redundancy from cancellation or a nonlinear response later in the model.",
        "",
        "| Student | Layers | Sum of single effects | Together | Remainder |",
        "|---|---|---:|---:|---:|",
        *lines,
        "",
    ]


def report(teacher, available):
    import order_checkpoint
    import order_control
    import order_depth
    import order_pair
    import order_reflect
    import order_repeat
    import work_orientation
    import work_preserve
    import work_relearn

    records = {kind: f.checked(kind) for kind in f.MODELS if f.marker(kind).exists()}
    if not records:
        return decisions(teacher, available)
    lines = [
        "### Can a card order intervention guide the weight edit?",
        "",
        "We [exchanged activations](ACTIVATIONS.md#can-activation-guided-training-reduce-sensitivity-to-card-order) between prompts with the matching card first and last. Both prompts already provide the necessary evidence. The gap is the last minus first preference for answering over requesting the measurement, in log odds at the first token. A positive gap favors answering with the matching card last. The layer selection used only the training catalog.",
        "",
        "Drop is the reduction in the signed gap when we swap activations at all four layers together. A negative final gap can indicate a reversed preference. We averaged both comparison directions per exhibit in the changed catalog and resampled the twelve exhibits together for each paired 95% bootstrap interval. These small development comparisons reuse the same names and measurements. Random and quiet layers can overlap selected layers.",
        "",
        "| Base | Selection | Layers | Training gap | Training drop | Changed gap | Changed drop | Positive /12 | Interval |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for kind, d in records.items():
        old = d["gaps"]["training"]
        new = changes(d)
        for mode in ("strong", "random", "quiet"):
            lines.append(
                row(
                    kind,
                    mode,
                    ", ".join(map(str, d["sites"][mode])),
                    f"{mean(old['base']):+.3f}",
                    f"{mean(old['base']) - mean(old[mode]):+.3f}",
                    f"{mean(new['base']):+.3f}",
                    *contrast(new["base"], new[mode]),
                )
            )
    lines += [
        "",
        "We used the same verified 120B actions to refit rank-eight input factors in four layers of each parent. Both orders trains on both positions at selected layers. Last only changes the training layouts. Random sites changes the layers. Each deployment includes the base and one exported adapter. Drift measures the largest relative RMS change in the adapter response on the four sets of protected inputs. Each loss averages six training steps. Absolute gap averages the magnitude of the order effect over all 24 comparisons before any cancellation.",
        "",
        "| File | Bytes | First loss | Last loss | Max drift | Signed gap | Absolute gap |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for kind, d in records.items():
        n = read(f.marker(kind))["config"]["bytes"]

        def stats(panels):
            return (
                f"{mean(collapse(panels)):+.3f}",
                f"{mean(abs(x) for name in ('changed', 'reverse') for x in panels[name]):.3f}",
            )

        lines.append(
            row(
                kind.title() + ", parent",
                f"{n + next(iter(d['edits'].values()))['bytes']:,}",
                "–",
                "–",
                "–",
                *stats({p: g["base"] for p, g in d["gaps"].items()}),
            )
        )
        for key in f.arms(kind):
            v = d["edits"][key]
            lines.append(
                row(
                    f.FILES[key],
                    f"{n + v['bytes']:,}",
                    f"{mean(v['loss'][:6]):.3f}",
                    f"{mean(v['loss'][-6:]):.3f}",
                    f"{max(v['drift']):.5f}",
                    *stats(v["gaps"]),
                )
            )
    return (
        [*lines, ""]
        + interactions(records)
        + order_repeat.report(records)
        + order_reflect.report()
        + order_control.report()
        + order_pair.report()
        + order_checkpoint.report()
        + order_depth.report()
        + export_table()
        + decisions(teacher, available)
        + work_preserve.report()
        + work_orientation.report()
        + work_relearn.report()
    )


def export_table():
    import card_order_cut as cut

    if not cut.DONE.exists():
        return []
    edits = cut.checked()
    cfg = read(cut.DONE)["config"]
    full = f.l.config()
    lines = [
        "### What survives if we cut the model after training?",
        "",
        "We [removed the same channels](ACTIVATIONS.md#does-training-at-full-width-help-after-the-cut) from all three full-width refits. The intact base and its adapter contribute separate parameters and bytes. We verified the surviving columns against both packed checkpoints, then reloaded the exported factors and compared their values exactly. Retained measures the fraction of squared input-factor change on the four edited layers that remains after removing columns. The parameter counts include padding. The tools, runtime and evidence are excluded.",
        "",
        "| Deployment | Base parameters | Adapter parameters | Base bytes | Adapter bytes | Total bytes | Retained |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def entry(label, base, adapter, n, size, retained):
        return row(
            label, *(f"{x:,}" for x in (base, adapter, n, size, n + size)), retained
        )

    lines.append(
        entry(
            "Each intact refit",
            full["base_parameters"],
            full["adapter_parameters"],
            full["base_bytes"],
            f.path(f.PRIMARY[0]).stat().st_size,
            "100%",
        )
    )
    for k, v in edits.items():
        lines.append(
            entry(
                f.FILES[k],
                cfg["parameters"],
                cfg["adapter_parameters"],
                cfg["bytes"],
                v["bytes"],
                f"{v['retained']:.1%}",
            )
        )
    if f.marker("cut").exists():
        direct = f.checked("cut")["edits"]
        if cfg["layers"]["return-random"] != direct["order-cut-random"]["layers"]:
            raise ValueError("Random layers no longer matched")
        lines.extend(
            [
                "",
                "Direct training on the cut and training before the cut use the same examples, budget and final file sizes. Only the random control guarantees a match in layer numbers. We chose to compare its transfer after seeing the intact results.",
            ]
        )
    return [*lines, ""]


def pair_counts(left, right):
    return f"{len(left - right)} / {len(left & right)} / {len(right - left)}"


def paired_rows(scores):
    import order_control
    import order_pair
    import order_reflect
    import rank_restore
    import work_mask
    import work_orientation as orientation

    comparisons = []
    for kind in f.MODELS:
        padded, *edits = order_reflect.arms(kind)
        comparisons.extend((padded, k) for k in edits)
        random, shifted, reduced, original = order_control.arms(kind)
        comparisons.extend((k, edits[0]) for k in (random, shifted, reduced))
        comparisons.append((original, reduced))
        packed, donors, chosen, other = order_pair.arms(kind)
        comparisons.extend(
            [
                (edits[0], packed),
                (padded, donors),
                (donors, chosen),
                (padded, chosen),
                (other, chosen),
                (packed, chosen),
            ]
        )
    for name, (parent, target) in rank_restore.ROUTES.items():
        selected, control = rank_restore.arms(name)
        comparisons.extend(
            ((parent, selected), (target, selected), (control, selected))
        )
    comparisons.extend(("order-cut-mapped", k) for k in f.LOCAL)
    comparisons.extend(("local-cut-full", k) for k in f.LOCAL if k != "local-cut-full")
    for k, sources in work_mask.SOURCES.items():
        comparisons.extend(((sources["intact"], k), (k, sources["cut"])))
    comparisons.extend((f.PRIMARY[0], key) for key in (*f.PROTECTED, *f.DELTA))
    for k in f.ORIENT:
        kind = f.family(k)
        comparisons.append((orientation.PARENTS[kind], k))
        if k != orientation.TARGETS[kind]:
            comparisons.append((orientation.TARGETS[kind], k))
    comparisons.append((orientation.TARGETS["intact"], orientation.TARGETS["cut"]))
    for kind, parent in (("intact", f.r.LIFT), ("cut", f.r.CUT)):
        primary, tail, control = f.arms(kind)
        comparisons.extend([(parent, primary), (tail, primary), (primary, control)])
    for arm in f.TITLES:
        key = "return-" + arm
        comparisons.extend([("order-intact-" + arm, key), ("order-cut-" + arm, key)])
    return [
        row(
            f.FILES.get(a, {f.r.LIFT: "Intact, lifted", f.r.CUT: "Cut, mapped"}.get(a)),
            f.FILES[b],
            *(pair_counts(x, y) for x, y in zip(scores[a], scores[b], strict=True)),
        )
        for a, b in comparisons
        if a in scores and b in scores
    ]


def breakdown(groups, base, edit):
    if len(groups) != 12 or len({len(g) for g in groups}) != 1 or not groups[0]:
        raise ValueError("Expected twelve balanced groups")
    universe = set.union(*groups)
    if len(universe) != sum(map(len, groups)) or not (base | edit) <= universe:
        raise ValueError("Inconsistent group assignment")
    delta = [len(g & edit) - len(g & base) for g in groups]
    points, up, interval = contrast([100 * x / len(groups[0]) for x in delta], [0] * 12)
    return points, interval, up, sum(x < 0 for x in delta)


def swap_changes(scores, panel):
    import order_reflect as o

    checks = []
    for kind in f.MODELS:
        zero, full, *_ = o.arms(kind)
        if zero in scores and full in scores:
            checks.append((kind, zero, full))
    if not checks:
        return []
    independent = panel.startswith("independent")
    qs = o.gate.panel() if independent else f.t.panel()
    groups = {}
    for q in qs:
        if q["need"] == "read":
            continue
        key = (q["name"], q["condition"], q["above"]) if independent else q["uid"]
        groups.setdefault(q["name"], set()).add(key)
    result = []
    for kind, zero, full in checks:
        for index, label in enumerate(("Grounded", "Strict")):
            stats = breakdown(
                list(groups.values()), scores[zero][index], scores[full][index]
            )
            result.append(row(kind.title(), label, *stats))
    return [
        f"### How widely did the swap help across exhibits on the {panel}?",
        "",
        "Compare full strength with the padded control. Up and down count exhibits with a net increase or decrease in completed decisions. Each exhibit contributes both inequalities and every tool condition. We resampled the twelve exhibits together with their paired results 2,000 times. The 95% intervals describe variation across these exhibits, excluding training variation and selection of the method. These exploratory panels reuse measurements.",
        "",
        "| Student | Criterion | Change in percentage points | 95% interval | Up /12 | Down /12 |",
        "|---|---|---:|---:|---:|---:|",
        *result,
        "",
    ]


def paired(scores, panel):
    lines = paired_rows(scores)
    if not lines:
        return []
    return [
        f"### Which decisions differ between order refits on the {panel}?",
        "",
        "Each entry counts successes unique to the left file, shared by both and unique to the right file. Every row compares the same questions and evidence. Grounded allows extra calls. Strict requires the minimal sequence. Reading supplies both records.",
        "",
        "| Left | Right | Grounded | Strict | Reading |",
        "|---|---|---:|---:|---:|",
        *lines,
        "",
        *swap_changes(scores, panel),
    ]


def outcomes(rows, expected):
    t = f.t
    cat = read(t.x.h.SNAPSHOT)
    grounded, extra, strict, reading = set(), set(), set(), set()
    for q, rec in zip(t.panel(), rows, strict=True):
        uid = q["uid"]
        if uid != rec["uid"]:
            raise ValueError("Wrong question order")
        result = t.e.score(q, rec["actions"], cat, t.e.pr.MODES["direct"], t.book)
        if q["need"] == "read":
            if result["minimal"]:
                reading.add(uid)
        elif result["correct"]:
            grounded.add(uid)
            if result["minimal"]:
                strict.add(uid)
            if result["lookups"] > len(t.e.NEEDS[q["need"]]):
                extra.add(uid)
    if (len(grounded), len(strict), len(reading)) != (
        expected["grounded"],
        len(expected["tools"]),
        expected["read"],
    ):
        raise ValueError("Catalog score mismatch")
    return grounded, extra, strict, reading


def decisions(teacher, available):
    import state_tools as st

    if f.r.LIFT not in available:
        return []
    gold = outcomes(read(f.t.marker("teacher", "direct"))["rows"], teacher)
    lines = [
        "### What did the refits retain from the teacher?",
        "",
        "These are standalone calls with the changed catalog, using 24 tokens per turn. Grounded requires a correct answer supported by both sources. Extra counts grounded answers that took unnecessary calls. Reversed counts those that used exactly the required calls in the opposite order. Strict requires the exact lookup sequence. Reading supplies both sources. Kept counts the same questions solved by the teacher for each measure.",
        "",
        "| File | Grounded /72 | Kept | Extra | Reversed | Strict /72 | Kept | Reading /24 | Kept |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    scores = {}
    for key in (
        "teacher",
        st.INTACT,
        f.r.LIFT,
        *f.r.FILES,
        *f.arms("intact"),
        *f.PROTECTED,
        *f.DELTA,
        st.BASE,
        f.r.CUT,
        *f.arms("cut"),
        *f.RETURNED,
        *f.ORIENT,
        *f.MASKS,
        *f.LOCAL,
        *f.RESTORE,
        *f.REFLECT,
        *f.CONTROLS,
        *f.PAIRS,
    ):
        if key == "teacher":
            score = gold
            label = "120B teacher"
        elif key in available:
            score = outcomes(
                read(st.marker(key, "direct"))["data"]["rows"], available[key][0]
            )
            label = st.ALL[key]
        else:
            continue
        g, e, s, r = score
        scores[key] = (g, s, r)
        lines.append(
            row(
                label,
                len(g),
                len(g & gold[0]),
                len(e),
                len(g - e - s),
                len(s),
                len(s & gold[2]),
                len(r),
                len(r & gold[3]),
            )
        )
    return [*lines, ""] + paired(scores, "changed catalog")


def next_counts(questions, left, right, condition):
    """Compare actions only when each file has just fetched the same correct card."""
    total = same = web_to_answer = answer_to_web = 0
    for q, a, b in zip(questions, left, right, strict=True):
        if a["uid"] != q["uid"] or b["uid"] != q["uid"]:
            raise ValueError("Misaligned tool histories")
        if q["condition"] != condition:
            continue
        total += 1
        x, y = a["actions"], b["actions"]
        if any(tuple(z[0][:2]) != ("facts", q["name"]) for z in (x, y)):
            continue
        same += 1
        web = ("web", q["month"])
        web_to_answer += tuple(x[1][:2]) == web and y[1][0] == "answer"
        answer_to_web += x[1][0] == "answer" and tuple(y[1][:2]) == web
    return total, same, web_to_answer, answer_to_web


def next_report(scores, mode):
    import gate_trial as gate
    import state_tools as tools
    import work_mask

    pairs = [
        (f.PRIMARY[0], "return-mapped"),
        ("delta-intact-full", "work-cut-full"),
        ("work-intact-rotate", "work-cut-rotate"),
        ("work-intact-scale", "work-cut-scale"),
    ]
    for k, sources in work_mask.SOURCES.items():
        pairs.extend(((sources["intact"], k), (k, sources["cut"])))
    rows = []
    for left, right in pairs:
        if left not in scores or right not in scores:
            continue
        for tag, study, panel, conditions in (
            ("First", tools, f.t.panel(), ("present", "other")),
            ("Independent", gate, gate.panel(), ("measurement", "wrong")),
        ):
            a, b = (read(study.marker(k, mode))["data"]["rows"] for k in (left, right))
            for c, label in zip(conditions, ("Relevant", "Misleading"), strict=True):
                total, matched, forward, reverse = next_counts(panel, a, b, c)
                if total != 24:
                    raise ValueError("Incomplete comparison")
                rows.append(
                    row(
                        f.FILES[left],
                        f.FILES[right],
                        tag,
                        label,
                        matched,
                        forward,
                        reverse,
                    )
                )
    if not rows:
        return []
    return [
        "### After the same successful first lookup, does narrowing change the next action?",
        "",
        "Both files saw the same question and retrieved the same correct card as their first action. Matched counts these common histories within each set of 24. Web requires the right month. Answer requires a parsed answer, which can still be wrong. With a relevant observation the model should answer. With a misleading one it should request the right month. The two catalogs share observations.",
        "",
        "| Left | Right | Catalog | Observation | Matched /24 | Web to answer | Answer to web |",
        "|---|---|---|---|---:|---:|---:|",
        *rows,
        "",
    ]


def triple(questions, wide, mask, cut, condition):
    counts = [0] * 7
    for q, a, m, b in zip(questions, wide, mask, cut, strict=True):
        if any(v["uid"] != q["uid"] for v in (a, m, b)):
            raise ValueError("Different replay")
        if q["condition"] != condition:
            continue
        counts[0] += 1
        flags = [tuple(v["actions"][0][:2]) == ("facts", q["name"]) for v in (a, m, b)]
        counts[1] += int(flags[0] != flags[1])
        counts[2] += int(flags[1] != flags[2])
        if all(flags):
            counts[3] += 1
            for i, v in enumerate((a, m, b)):
                counts[4 + i] += tuple(v["actions"][1][:2]) == ("web", q["month"])
    return counts


def mask_table(scores, mode):
    import gate_trial as gate
    import state_tools as tools
    import work_mask

    rows = []
    for key, sources in work_mask.SOURCES.items():
        keys = (sources["intact"], key, sources["cut"])
        if not all(k in scores for k in keys):
            continue
        for tag, study, panel, conditions in (
            ("First", tools, f.t.panel(), ("present", "other")),
            ("Independent", gate, gate.panel(), ("measurement", "wrong")),
        ):
            actions = [read(study.marker(k, mode))["data"]["rows"] for k in keys]
            for c, label in zip(conditions, ("Relevant", "Misleading"), strict=True):
                total, *result = triple(panel, *actions, c)
                if total != 24:
                    raise ValueError("Missing questions")
                rows.append(row(f.FILES[key], tag, label, *result))
    if not rows:
        return []
    data = work_mask.checked()
    return [
        "### Does removing just the adapter columns change the lookup?",
        "",
        f"We [masked the same channels](ACTIVATIONS.md#which-deletion-changes-the-second-action) without shrinking the underlying model. The mask removes {data['mask-intact-parent']['removed']:.2%} of squared adapter weight in the original and {data['mask-intact-full']['removed']:.2%} after repair. The two change counts measure flips in first-call correctness among 24 questions. Shared requires the same correct first lookup in all three runs. The final three columns count requests for the correct month among those shared histories. The ideal is zero on relevant observations and all shared cases on misleading ones.",
        "",
        "| Mask | Catalog | Observation | First changed by mask | First changed by cut | Shared | Wide web | Masked web | Cut web |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
