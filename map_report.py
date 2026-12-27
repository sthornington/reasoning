"""Static, keyboard-accessible navigation over aggregate results. No model outputs on the site."""

import statistics
from pathlib import Path

from activation_map import OUT, stats
from followups import load, row


def heatmap(rows, labels, chosen):
    values = [statistics.fmean(r["contrast"]) for r in rows]
    largest = max([abs(v) for v in values] + [1e-12])
    blocks = []
    for i, (label, value, r) in enumerate(zip(labels, values, rows, strict=True)):
        color = "14,131,109" if value >= 0 else "193,93,21"
        border = "outline:2px solid currentColor;" if i in chosen else ""
        alpha = 0.04 + 0.40 * (abs(value) / largest) ** 0.5
        blocks.append(
            f'<details class="cell" style="background:rgba({color},{alpha:.3f});{border}"><summary>{label}<br><b>{value:+.2f}</b></summary><p>Crossing {statistics.fmean(r["cross"]):+.3f}<br>Control {statistics.fmean(r["same"]):+.3f}<br>Flips {sum(r["flipped"])} of {len(r["flipped"]) * 2}<br>Control flips {sum(r["control_flips"])} of {len(r["flipped"]) * 4}</p></details>'
        )
    return '<div class="sitemap">' + "".join(blocks) + "</div>"


def table(names, data):
    lines = [
        "| Site | Crossing | Control | Difference | 95% interval | Decision flips | Control flips |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in zip(names, data, strict=True):
        summary = stats(r)
        n = len(r["contrast"])
        a, b = summary["interval"]
        lines.append(
            row(
                name,
                *[f"{summary[k]:+.3f}" for k in ("cross", "same", "contrast")],
                f"{a:+.3f} to {b:+.3f}",
                f"{summary['flips']}/{2 * n}",
                f"{summary['control_flips']}/{4 * n}",
            )
        )
    return lines


def results():
    lines = [
        "# Where a changed measurement changes a decision",
        "",
        "A single digit changes in a corrected reading. Does a particular block pass on the digit, or does its effect depend on whether the correct decision changes? We swap activations between matched inputs to find candidates. [Read the protocol and controls](ACTIVATIONS.md).",
        "",
        "This map covers a 3.22B dense student after search training. The values are differences in A versus B logits. For a decision that should change, we measure how far the swap moves the model toward the other choice. We subtract the same shift when the identical digit change leaves the correct decision unchanged. A positive result suggests a role in the comparison. Only independent weight tests can show the consequences of editing that site.",
    ]
    if not (OUT / "map.json").exists():
        return (
            "\n".join(lines)
            + "\n\nThe discovery sweep is pending. Tables appear only after each stage finishes.\n"
        )
    scan = load(OUT / "map.json")
    picked = scan["selection"]
    n = sum(all(r) for r in scan["baseline"]["first_token"])
    lines += [
        "",
        "## Explore the 52 sites",
        "",
        f"The unedited model generated both correct first tokens on {n} of 12 discovery families. The largest signed effect was at **{picked[0]}**. Layer and head numbers start at zero. Outlines mark sites selected for replication. Green indicates a positive effect, amber a negative one. Color intensity scales to the strongest absolute effect within each grid. Open any cell for the underlying shifts.",
        "",
        "A flip counts a change from the correct side of the A versus B margin to the wrong one. Denominators include all attempts. The earlier margin can already be wrong. Neither the chosen word nor the margin guarantees an accurate report citation.",
        "",
    ]
    for kind, title in [("attn", "Attention outputs"), ("mlp", "Feed-forward outputs")]:
        keys = [f"{i}.{kind}" for i in range(26)]
        lines += [
            "### " + title,
            "",
            heatmap(
                [scan["rows"][k] for k in keys],
                [str(i) for i in range(26)],
                {i for i, k in enumerate(keys) if k in picked},
            ),
            "",
        ]
    lines += [
        "## Replication on new cases",
        "",
        "The same 24 new families appear with familiar and changed correction wording. Only the leading site also gets position-specific swaps. Intervals resample families together. A comparison is provisional when its interval includes zero. The pre-digit swap is a negative control.",
        "",
    ]
    for wording, title in [
        ("familiar", "Familiar wording"),
        ("variant", "Changed wording"),
    ]:
        if not (OUT / (wording + ".json")).exists():
            continue
        rep = load(OUT / (wording + ".json"))
        assert rep["selection"] == picked
        base = rep["baseline"]
        lines += [
            "### " + title,
            "",
            f"The unedited model produced both correct first tokens on {sum(all(v) for v in base['first_token'])} of 24 families.",
            "",
            *table(rep["rows"], rep["rows"].values()),
            "",
        ]
    if (OUT / "heads.json").exists():
        heads = load(OUT / "heads.json")
        assert heads["model"] == scan["model"]
        selection = heads["selection"]
        lines += [
            "## Individual attention heads",
            "",
            f"At {heads['key']}, head {selection['peak']} has the largest signed discovery effect. Head {selection['quiet']} is the quiet control. Head {selection['matched']} is the control selected by weight norm. The grid shows discovery results. The table tests those choices on new cases.",
            "",
            heatmap(
                heads["rows"],
                [str(i) for i in range(len(heads["rows"]))],
                set(selection.values()),
            ),
            "",
        ]
        names = []
        data = []
        for wording in ("familiar", "variant"):
            p = OUT / ("heads-" + wording + ".json")
            if not p.exists():
                continue
            check = load(p)
            assert check["selection"] == selection
            for k, v in check["rows"].items():
                names.append(f"{wording.title()} · {k} {selection[k]}")
                data.append(v)
        if names:
            lines += [*table(names, data), ""]
    if (OUT / "pair.json").exists():
        study = load(OUT / "pair.json")
        first, second, control = study["heads"]
        lines += [
            "## Do two heads work together?",
            "",
            f"This exploratory check swaps heads {first} and {second} together. The comparison swaps {first} with norm control {control}. Interaction is the combined effect minus the sum of the individual effects. Nonzero values can arise from downstream nonlinearities. All results reuse the replication cases.",
            "",
            "| Wording | Heads | Combined effect | Sum of individuals | Interaction | 95% interval | Flips /48 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for wording, d in study["results"].items():
            for name, partner, key in [
                ("pair", second, "interaction"),
                ("control", control, "control_interaction"),
            ]:
                obs = d[name]
                combined = statistics.fmean(obs["contrast"])
                diff = statistics.fmean(d[key])
                a, b = stats({**obs, "contrast": d[key]})["interval"]
                lines.append(
                    row(
                        wording.title(),
                        f"{first} + {partner}",
                        f"{combined:+.3f}",
                        f"{combined - diff:+.3f}",
                        f"{diff:+.3f}",
                        f"{a:+.3f} to {b:+.3f}",
                        sum(obs["flipped"]),
                    )
                )
        lines += [""]
    folder = OUT / "edits"
    if (folder / "unchanged.json").exists():
        lines += [
            "## Direct changes to the weights",
            "",
            "Each arm starts from the intact checkpoint. Zero removes one head's output contribution. Up multiplies it by 1.25. Both choices and citations must be right on each of 48 new pairs per wording. Losses and gains are counted against the unedited model across all three versions. The reasoning and search columns count correct answers and show the number of earlier successes lost in parentheses. No candidate is written back to the original checkpoint.",
            "",
            "| Intervention | Familiar | Changed | New | Pairs lost | Pairs gained | Reasoning /96 | Decisions /40 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        ref = load(folder / "unchanged.json")
        for name in (
            "unchanged",
            "peak_zero",
            "quiet_zero",
            "matched_zero",
            "peak_up",
            "matched_up",
        ):
            p = folder / (name + ".json")
            if not p.exists():
                continue
            values = load(p)
            assert values["digest"] == ref["digest"]
            scores = values["scores"]
            modes = ("familiar", "variant", "novel")
            pairs = [
                (a, b)
                for k in modes
                for a, b in zip(ref["scores"][k], scores[k], strict=True)
            ]
            lines.append(
                row(
                    name.replace("_", " ").title(),
                    *[sum(scores[k]) for k in modes],
                    sum(a and not b for a, b in pairs),
                    sum(b and not a for a, b in pairs),
                    *[
                        f"{sum(scores[k])} (−{sum(a and not b for a, b in zip(ref['scores'][k], scores[k], strict=True))})"
                        for k in ("earlier", "search")
                    ],
                )
            )
    if (folder / "unchanged.json").exists() and (OUT / "iq_varied_1917.json").exists():
        lines += [
            "",
            "## Does training move the signal?",
            "",
            "This exploratory replay holds the prompts and selected sites fixed. Both checkpoints learned the same actions. One saw a single correction phrase and the other saw eight. Effects are signed differences in logits. The last column requires correct decisions with report numbers on all answers to each of 48 further pairs.",
            "",
            "| Training | Wording | Leading block | Other block | Quiet block | Peak head | Complete pairs |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        original = load(folder / "unchanged.json")["scores"]
        for wording in ("familiar", "variant"):
            rb = load(OUT / (wording + ".json"))["rows"]
            rh = load(OUT / ("heads-" + wording + ".json"))["rows"]

            def number(data):
                return f"{statistics.fmean(data['contrast']):+.3f}"

            lines.append(
                row(
                    "Single",
                    wording,
                    *[number(rb[k + ".all"]) for k in picked],
                    number(rh["peak"]),
                    sum(original[wording]),
                )
            )
            for label, title in [
                ("iq_varied_1917", "Varied"),
                ("iq_program_7093", "Single, seed 2"),
                ("iq_varied_7093", "Varied, seed 2"),
            ]:
                file = OUT / (label + ".json")
                if not file.exists():
                    continue
                trial = load(file)
                assert trial["reference"] == scan["model"]
                d = trial["results"][wording]
                lines.append(
                    row(
                        title,
                        wording,
                        *[number(d["rows"][k]) for k in picked],
                        number(d["rows"]["peak"]),
                        sum(d["decisions"]),
                    )
                )
    if (OUT / "cpu-check.json").exists():
        check = load(OUT / "cpu-check.json")
        max_error = max(item["relative_error"] for item in check.values())
        lines += [
            "",
            "## Rotation verification",
            "",
            f"The initial GPU run stopped at the orthogonality check. The container enables reduced-precision TF32 for float32 matrix products. The revised calculation checks orthogonality in double precision. An independent CPU check used the student's real layer-7 weights and synthetic attention patterns. Its maximum relative output error across three orientations was {max_error:.2g}. This tests the algebra. We report effects on real prompts separately when the complete BF16 comparison finishes.",
        ]
    if (OUT / "basis.json").exists():
        basis = load(OUT / "basis.json")
        assert basis["model"] == scan["model"]
        lines += [
            "",
            "## Can a rotation concentrate the signal?",
            "",
            "We learn one axis from how the leading head changes when the corrected value crosses the comparison point. We rotate the corresponding value projection and all four output projections sharing it. In exact arithmetic, the two rotations cancel. A linear decision rule has an equivalent rule in the new basis. This tests how much useful variation fits in one coordinate.",
            "",
            "Shares measure the fraction of squared interaction signal in that coordinate. Background uses ordinary activations. The strongest original coordinate and the aligned axis are selected on the discovery families. The random axis uses a fixed seed. Rotation changes and one-column removal changes count different top tokens across all 144 prompts, first against the original and then against the rotated model. A nonzero rotation count signals a precision confound. Pair counts require both correct initial tokens out of 24 changing decisions.",
            "",
            "| Basis | Discovery share | Replication share | Background share | Rotation changes | Removal changes | Pairs before removal | Pairs after |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, d in basis["rows"].items():
            lines.append(
                row(
                    name.title(),
                    *[f"{100 * d[k]:.2f}%" for k in ("map", "replicate", "background")],
                    d["rotation"]["flips"],
                    d["cut"]["flips"],
                    d["rotation"]["correct_pairs"],
                    d["cut"]["correct_pairs"],
                )
            )
    if (OUT / "origin.json").exists():
        lines += [
            "",
            "## Does the signal depend on context at this site?",
            "",
            "This exploratory follow-up holds the receiving prompt fixed. We add the activation change from a different comparison context at the same site. If a plain digit signal works equally well, the later network may do the context-dependent processing. A difference suggests the signal already depends on context. An artificial combination can be unfamiliar to the model. This reuses the 24 replication families.",
            "",
            "| Site | Original change | Imported change | Difference | 95% interval |",
            "|---|---:|---:|---:|---:|",
        ]
        for site, d in load(OUT / "origin.json").items():
            metrics = stats(d)
            a, b = metrics["interval"]
            lines.append(
                row(
                    site,
                    *[f"{metrics[k]:+.3f}" for k in ("cross", "same", "contrast")],
                    f"{a:+.3f} to {b:+.3f}",
                )
            )
    lines += [
        "",
        "[Compare with removing whole layers](reports/inquiry.md) · [Check unaided reasoning and tool use](reports/cognition.md)",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    Path("reports/activations.md").write_text(results())
