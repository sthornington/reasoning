"""Aggregate effects of the matched intervention and the independently loaded files."""

import random
from statistics import mean

import rule_product_files as f
from followups import row

q = f.q


def stable(data):
    return {
        j
        for j in range(q.N)
        if all(data[k][2 * j + i][1] for k in ("check", "wording") for i in (0, 1))
    }


def compare(results):
    rows = []
    for name in ("product-high", "product-low", "grow-high", "grow-low"):
        refs = ["shield"]
        if name.endswith("-high"):
            refs.append(name.replace("-high", "-low"))
        for ref in refs:
            if name not in results or ref not in results:
                continue
            new, prior = results[name], results[ref]
            rows.append(
                row(name, ref, len(new), len(prior), len(new - prior), len(prior - new))
            )
    if not rows:
        return []
    return [
        "This extra check on the deployed files requires both products to be completed correctly under both phrasings. Gains and losses compare the same 32 pairs. All four prompts still supply the first digit.",
        "",
        "| File | Reference | Solved | Reference solved | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def interval(values):
    rng = random.Random(q.SEED + 1)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(1000))
    return f"{draws[24]:+.3f} to {draws[974]:+.3f}"


def report():
    if not f.DONE.exists():
        return []
    import rule_product_digits as d

    data = f.checked()
    rows, files, tests = [], [], []
    for name, rec in data["files"].items():
        files.append(
            row(
                name,
                ", ".join(str(i) for i, w in enumerate(rec["widths"]) if w == 8448),
                rec["widths"].count(5376),
                f"{rec['parameters']:,}",
                f"{rec['bytes']:,}",
                f"{rec['adapter']:,}",
            )
        )
    for split in q.SPLITS:
        s = data["surveys"][split]
        base = mean(s["baseline"][0])
        for layer, arms in sorted(s["sites"].items(), key=lambda z: int(z[0])):
            sites = data["sites"]
            label = next((k for k, v in sites.items() if int(layer) in v), "—")
            diff = q.contrast(arms)
            rows.append(
                row(
                    split,
                    layer,
                    label,
                    f"{base:.3f}",
                    *(f"{mean(a[0]) - base:+.3f}" for a in arms),
                    f"{mean(diff):+.3f}",
                    interval(diff),
                    sum(s["baseline"][1]),
                    *(sum(a[1]) for a in arms),
                )
            )
    robust = {}
    for name in d.ROLES:
        result = d.checked(name) if d.marker(name).exists() else {}
        if result:
            robust[name] = stable(d.read(d.marker(name))["data"])
        for split in q.SPLITS:
            val = (
                data["during"][split]
                if name == "during"
                else data["surveys"][split]["baseline"]
                if name == f.PARENT
                else data["files"][name]["tests"][split]
            )
            tests.append(
                row(
                    split,
                    name,
                    f"{mean(val[0]):.3f}",
                    sum(val[1]),
                    sum(x * y for x, y in zip(val[1][::2], val[1][1::2], strict=True)),
                    *result.get(split, ["—"] * 3),
                )
            )
    return [
        "### Which layers respond to the changed factor?",
        "",
        "In the [product test](ACTIVATIONS.md#which-physical-weights-restore-a-changed-multiplication), the work field supplies the expression and the shared hundreds digit. Base is Shield’s mean logit margin of the correct tens digit over its partner’s digit. Own and Other are changes from Base after adding the missing feed-forward output from the same question or its partner. Difference compares the two changes. The interval resamples the 32 pairs 1,000 times per site. Selection used discovery. Check uses separate products. Wording reuses the check products. The intervals are descriptive and unadjusted for multiple sites. The last three columns count correct leading tokens over the whole vocabulary out of 64.",
        "",
        "| Split | Layer | Group | Base | Own | Other | Difference | 95% interval | Before | Matched | Swapped |",
        "|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|",
        *rows,
        "",
        "Grow restores four layers and keeps all other widths. Product restores the same layers but removes 768 channels at twelve other sites. Totals include the adapter. Low and High each restore one layer from each depth group.",
        "",
        "| File | Restored layers | Trimmed layers | Parameters | Bytes | Adapter bytes |",
        "|---|---|---:|---:|---:|---:|",
        *files,
        "",
        "Margin, Digit and Pairs use the decoded weights. The last three columns use the independent deployment engine. Complete requires the correct remaining two digits and a number boundary. A pair requires both products. Both engines receive the hundreds digit. Independent reasoning tests supply no intermediate values.",
        "",
        "| Split | File | Margin | Digit /64 | Pairs /32 | Runtime digit /64 | Complete /64 | Complete pairs /32 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *tests,
        "",
        *compare(robust),
    ]
