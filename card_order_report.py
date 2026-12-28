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


def report(teacher, available):
    import work_preserve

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
        + export_table()
        + decisions(teacher, available)
        + work_preserve.report()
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
    comparisons = []
    comparisons.extend((f.PRIMARY[0], key) for key in (*f.PROTECTED, *f.DELTA))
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
