"""Pair-level changes after moving a fitted circuit into a narrower deployment."""

import rule_bridge_trial as test
from followups import row
from rule_align_report import guards
from signed_transfer import answers
from timed_report import change

b, t = test.b, test.t
MODES = {"00": "static", "10": "first"}


def comparison(base, current, donor, teacher):
    result = [len(current), *change(base, current)]
    if donor is None:
        result.extend(["–"] * 2)
    else:
        result.extend([len(donor), len(donor - current)])
    if teacher is None:
        return [*result, *(["–"] * 5)]
    governed = current & teacher
    return [
        *result,
        len(teacher),
        len(governed),
        len(teacher - current),
        len(governed - base),
        len((base & teacher) - current),
    ]


def reference(panel, bench, budget):
    if not bench.marker("teacher", budget).exists():
        return None
    data = bench.checked("teacher", budget)
    if isinstance(data, tuple):
        data = data[0]
    return answers(bench.questions(), data["rows"])


def donor_scores(panel):
    if panel == "Fifth":
        if not b.fifth.marker("same", 768).exists():
            return None
        doc = b.fifth.checked("same", 768)
    else:
        if not test.trial.marker("same", panel).exists():
            return None
        doc = test.trial.checked("same", panel)
    return t.e.pairs(doc["modes"]["10"]["scores"])


def direct_donor():
    data = test.trial.checked("same")["modes"]["10"]["scores"]
    result = {k: t.e.pairs(v) for k, v in data.items() if k not in test.trial.GUARDS}
    if b.fifth.marker("same", 24).exists():
        data = b.fifth.checked("same", 24)["modes"]["10"]["scores"]
        result["Fifth"] = t.e.pairs(data["brief"])
        result["Fifth extended"] = t.e.pairs(data["extended"])
    return result


def contrast(groups):
    """Exact percentile bounds for the empirical within-panel cluster bootstrap."""
    from collections import Counter

    if len(groups) != 3:
        raise ValueError("Incomplete cross-width checks")
    counts = Counter({0: 1})
    gain = loss = positive = negative = 0
    for start, end in groups:
        if not (start | end) <= set(range(72)):
            raise ValueError("Unknown prompt pair")
        gain += len(end - start)
        loss += len(start - end)
        deltas = [
            sum((i in end) - (i in start) for i in range(j, j + 6))
            for j in range(0, 72, 6)
        ]
        positive += sum(v > 0 for v in deltas)
        negative += sum(v < 0 for v in deltas)
        freq = Counter(deltas)
        for _ in range(12):
            nxt = Counter()
            for v, n in counts.items():
                for d, f in freq.items():
                    nxt[v + d] += n * f
            counts = nxt
    if counts.total() != 12**36:
        raise ValueError("Lost bootstrap draws")

    def quantile(part):
        acc = 0
        for x in sorted(counts):
            acc += counts[x]
            if acc * 40 >= part * 12**36:
                return x
        raise ValueError("Missing percentile")

    return [gain, loss, positive, negative, f"{quantile(1):+d} to {quantile(39):+d}"]


def paired_transfers(direct):
    lines = []
    for control in ("copy", "reversed", "silent"):
        if control not in direct or "matched" not in direct:
            continue
        for mode, label in MODES.items():
            for prompt, suffix in (("Brief", ""), ("Extended", " extended")):
                groups = [
                    tuple(
                        t.e.pairs(direct[k][mode]["scores"][panel + suffix])
                        for k in (control, "matched")
                    )
                    for panel in b.TEST
                ]
                lines.append(row(control, label, prompt, *contrast(groups)))
    if not lines:
        return []
    return [
        "This exploratory comparison uses the control in the first column as the reference and the matched fit as the candidate. Gains and losses count pairs out of 216. Improved and worsened count groups of names with a net change across their six pairs. The descriptive intervals use the entire bootstrap distribution from sampling twelve groups with replacement separately in each of the three panels. These panels share a generator and a model family.",
        "",
        "| Reference | Schedule | Prompt | Gained | Lost | Improved /36 | Worsened /36 | Net 95% interval |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def report():
    if not b.DONE.exists():
        return []
    fit = b.checked()
    cfg = b.read(b.DONE)["config"]
    lines = [
        "### Can a fitted gate move into a narrower file?",
        "",
        f"The [transfer test](ACTIVATIONS.md#can-an-identified-gate-survive-a-second-physical-cut) moves 24 channels from the 2.69B student into a separate cut of the same parent. Every recipient has {cfg['parameters']:,} parameters and {cfg['bytes']:,} bytes. The selected channels accounted for {fit['share'] * 100:.5f}% of the measured output energy on the training and protection cases.",
        "",
        "Copy repacks the donor rows. Matched fits their responses using 128 pairs solved by the teacher. Reversed swaps only the rule targets within those pairs. Silent zeros the transferred clue rows. All four use identical packed output columns. Errors compare the reloaded rows with the donor on the same inputs under both instructions. They are root mean squares for gate and clue before activation, and for their product after applying SiLU to the gate. Output quantization and subsequent generation can change the answer independently.",
        "",
        "| Panel | File | Gate error | Clue error | Product error |",
        "|---|---|---:|---:|---:|",
    ]
    for label in ("fit", *b.TEST):
        for k in b.METHODS:
            lines.append(row(label, k, *(f"{v:.5g}" for v in fit["errors"][label][k])))
    lines.append("")
    if not test.marker("raw").exists():
        return lines
    wins, protected, costs = [], [], []
    direct = {}
    donor = direct_donor()
    teacher = {k: reference(k, v, 24) for k, v in b.TEST.items()}
    for k in test.FILES:
        if not test.marker(k).exists():
            continue
        data = test.checked(k)
        direct[k] = data["modes"]
        if k == "restore":
            continue
        if k == "raw":
            baseline = data["modes"]["00"]["scores"]
        for mode, label in MODES.items():
            if k == "raw" and mode != "00":
                continue
            name = f"{k} {label}"
            arm = data["modes"][mode]
            scores = arm["scores"]
            for panel in b.TEST:
                for prompt, suffix in (("Brief", ""), ("Extended", " extended")):
                    key = panel + suffix
                    wins.append(
                        row(
                            panel,
                            prompt,
                            name,
                            *comparison(
                                t.e.pairs(baseline[key]),
                                t.e.pairs(scores[key]),
                                donor.get(key),
                                teacher[panel],
                            ),
                        )
                    )
            protected.extend(guards(name, baseline, scores))
            costs.append(
                row(
                    "Short",
                    name,
                    arm["tokens"],
                    f"{arm['seconds']:.2f}",
                    f"{sum(data['buffers'].values()):,.2f}",
                    arm["state"],
                )
            )
    for panel, bench in b.TEST.items():
        if not test.marker("raw", panel).exists():
            continue
        target = reference(panel, bench, 768)
        original = donor_scores(panel)
        for k in test.LONG:
            if not test.marker(k, panel).exists():
                continue
            data = test.checked(k, panel)
            if k == "raw":
                base = t.e.pairs(data["modes"]["00"]["scores"])
            for mode, label in MODES.items():
                if k == "raw" and mode != "00":
                    continue
                name = f"{k} {label}"
                arm = data["modes"][mode]
                wins.append(
                    row(
                        panel,
                        "768 tokens",
                        name,
                        *comparison(base, t.e.pairs(arm["scores"]), original, target),
                    )
                )
                costs.append(
                    row(
                        panel,
                        name,
                        sum(x[2] for x in data["work"]) + sum(arm["lengths"]),
                        f"{data['seconds'] + arm['seconds']:.2f}",
                        f"{sum(data['buffers'].values()):,.2f}",
                        data["state"],
                    )
                )
    restore = (
        "A fresh load of the raw file reproduced all replies."
        if test.marker("restore").exists()
        else "The independent raw replay is pending."
    )
    return [
        *lines,
        "Each pair requires two correct free replies. Gains and losses compare with the raw 2.39B file. Static uses the packed weights unchanged. First doubles the selected up rows at the first answer token only. The donor uses that same first-token schedule. Donor missing counts donor successes the smaller model lost. Net intervals resample twelve name groups. The teacher has the same token allowance, with its usual brief instruction on both 24-token conditions. Dashes mean the corresponding comparison is pending.",
        "",
        "| Panel | Prompt | Deployment | Pairs /72 | Gain | Loss | Net 95% interval | Donor | Donor missing | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *wins,
        "",
        *paired_transfers(direct),
        "These guard cases count individual replies. A correct request alone cannot establish successful use of the evidence. "
        + restore,
        "",
        "| Deployment | Task | Cases | Raw | Current | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|",
        *protected,
        "",
        "Short runs combine all six presentations of 144 questions with 156 guard prompts. Each longer run uses a single presentation. Timings exclude loading. Buffers cover reported device allocations. The switch state holds two copies of the selected rows and their indices in the test runner, including during static comparisons.",
        "",
        "| Run | Deployment | Tokens | Seconds | Buffers MiB | Switch bytes |",
        "|---|---|---:|---:|---:|---:|",
        *costs,
        "",
    ]
