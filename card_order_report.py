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
    return [*lines, ""] + decisions(teacher, available)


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
    for key in (
        "teacher",
        st.INTACT,
        f.r.LIFT,
        *f.r.FILES,
        *f.arms("intact"),
        st.BASE,
        f.r.CUT,
        *f.arms("cut"),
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
    return [*lines, ""]
