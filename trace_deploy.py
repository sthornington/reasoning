"""Carry the generated-context and prompt calibrations into standalone evaluation."""

import argparse
import fcntl
from statistics import mean

import drift_fit as drift
import drift_report
import portable_reasoning as pr
import precision_trial as trial
import route_interactive as tool
import trace_width as w
from binding_portable import weights
from followups import row, wins
from matched_width import FMT
from relay_study import protocol
from route_suffix import FINAL
from skills_probe import LAB, digest
from width_study import read

CORRECTIONS = {"drift_" + k: k for k in drift.ARMS}
MODELS = {
    "source": w.PARENT,
    **{k: w.name(k) for k in w.ARMS},
    **{k: drift.name(arm) for k, arm in CORRECTIONS.items()},
}


def marker(arm):
    if arm in CORRECTIONS:
        return drift.done(CORRECTIONS[arm])
    return w.done(arm)


def title(arm):
    if arm == "source":
        return "First 3.22B export"
    if arm in CORRECTIONS:
        return drift.ARMS[CORRECTIONS[arm]] + " · 3072"
    method, width = w.ARMS[arm]
    return f"{method.title()} · {width}"


def deployed():
    return {v: title(k) for k, v in MODELS.items() if k != "source"}


def tag(arm):
    return MODELS[arm] + "-readout"


def parent_id(arm):
    if arm == "source":
        return w.spec()["source"]
    if arm in CORRECTIONS:
        drift.validate(CORRECTIONS[arm])
    else:
        w.validate(arm)
    return read(marker(arm))["model"]


def config(arm):
    info = pr.export_info(MODELS[arm], FMT)
    if info["source"] != parent_id(arm):
        raise ValueError("Different Q4 source")
    return {
        **tool.setup("base-q4"),
        "weights": info,
        "model": info["sha256"],
        "routes": protocol(FINAL),
        "guard": pr.PINNED,
    }


def prepare(arm):
    expected = parent_id(arm)
    name = MODELS[arm]
    with (LAB / name / "convert.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _, info = weights(name, FMT)
        if info["source"] != expected:
            raise ValueError("Mismatched Q4 export")
    print("Prepared", arm, info["parameters"], info["bytes"], flush=True)


def run(arm, mode):
    if mode == "prepare":
        prepare(arm)
        return
    name = MODELS[arm]
    cfg = config(arm)
    if mode == "direct":
        trial.deploy(tag(arm), cfg, name, FMT)
    else:
        pr.run(name, FMT, mode)


def jobs():
    from campaign import Work
    from contrast_width import MARKER as contrast_verified

    for arm, name in MODELS.items():
        validation = (contrast_verified,) if arm in w.CONTRAST else ()
        if arm != "source":
            yield Work(
                "trace-convert-" + arm,
                LAB / name / "portable" / (FMT + ".json"),
                ("python3", "-u", "trace_deploy.py", arm, "prepare"),
                (marker(arm), *validation),
            )
        yield Work(
            "trace-direct-" + arm,
            tool.done(tag(arm)),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "trace_deploy.py",
                arm,
                "direct",
            ),
            (
                pr.TOKENS,
                tool.done("base-q4"),
                LAB / name / "portable" / (FMT + ".json"),
                *validation,
                *(
                    [marker(arm)]
                    if arm != "source"
                    else [LAB / name / "confirmed.json"]
                ),
            ),
        )
    for key in (drift.BASE, *CORRECTIONS, *(k for k in w.ARMS if k != drift.BASE)):
        arm = MODELS[key]
        yield Work(
            "trace-long-" + key,
            pr.destination(arm, FMT, False) / "deliberating-complete.json",
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "trace_deploy.py",
                key,
                "deliberating",
            ),
            (tool.done(tag(key)),),
        )


def differences(left, right, position):
    if len(left) != 32 or len(right) != 32 or position not in (0, 1):
        raise ValueError("Expected 16 matched question pairs")
    changes = [
        100 * (a[position] - b[position]) for a, b in zip(left, right, strict=True)
    ]
    return [(a + b) / 2 for a, b in zip(changes[::2], changes[1::2], strict=True)]


def difference_cells(left, right):
    from condition_report import interval

    q, g = [differences(left, right, pos) for pos in (0, 1)]
    cells = []
    for d in (q, g):
        change = mean(d)
        display = f"{change:+.3f}" if 0 < abs(change) < 0.005 else f"{change:+.2f}"
        cells.extend((sum(x > 0 for x in d), display, interval(d)))
    cells.append(sum(x > 0 and y > 0 for x, y in zip(q, g, strict=True)))
    return cells


def paired_differences():
    rows = []
    mixed = []
    for width in w.WIDTHS:
        a, b = [f"{k}_{width}" for k in w.KINDS_OF_INPUT]
        if not (w.done(a).exists() and w.done(b).exists()):
            continue
        left, right = w.validate(a), w.validate(b)
        if left["positions"] != right["positions"]:
            raise ValueError("Different token budgets")
        for key in w.BLOCKS:
            cells = difference_cells(left["effects"][key], right["effects"][key])
            rows.append(row(width, key.title(), *cells))
        if w.done(f"mixed_{width}").exists():
            target = w.validate(f"mixed_{width}")
            if target["positions"] != left["positions"]:
                raise ValueError("Different calibration length in mixed follow-up")
            for kind, ref in zip(w.KINDS_OF_INPUT, (left, right), strict=True):
                cells = difference_cells(
                    ref["effects"]["all"], target["effects"]["all"]
                )
                mixed.append(row(width, kind.title(), *cells))
    if not rows:
        return []
    columns = "| Question gains /16 | Change | 95% interval | Prefix gains /16 | Change | 95% interval | Both /16 |"
    align = "|---:|---|---:|---:|---|---:|---:|---|---:|"
    out = [
        "### Which positions benefit from calibration on generated tokens?",
        "",
        "Subtract the distance after calibration on generated positions from the distance after calibration on questions. Positive values favor generated positions. Gains give the number of pairs where the mean distance fell. The changes are in percentage points of total variation. The exploratory 95% intervals use 2,000 resamples of 16 pairs, each containing two versions of a problem. The end of the same generated prefix is supplied to every model.",
        "",
        "The final column counts pairs where the edit came closer at both points.",
        "",
        "| Width | Blocks " + columns,
        align,
        *rows,
        "",
    ]
    if mixed:
        out += [
            "### Does combining the positions help at both points?",
            "",
            "Positive changes favor mixed calibration over the named reference. We reused the same 16 pairs for this exploratory follow-up with all 26 edited blocks active. Both sets of positions contributed equally to the activation statistics of the same 3.22B source.",
            "",
            "| Width | Reference " + columns,
            align,
            *mixed,
            "",
        ]
    return out


def transfer_counts(before, after):
    return [
        n
        for a, b in zip(before, after, strict=True)
        for n in (len(a & b), len(a - b), len(b - a))
    ]


def results():
    mapping = []
    overlap = []
    successes = {}
    outcomes = []
    for arm, name in MODELS.items():
        if arm in w.ARMS:
            if not w.done(arm).exists():
                continue
            data = w.validate(arm)
            mapping.append(
                row(
                    title(arm),
                    f"{data['parameters']:,}",
                    f"{data['positions']:,}",
                    *[
                        f"{mean(x[pos] for x in data['effects'][k]):.4f}"
                        for k in w.BLOCKS
                        for pos in (0, 1)
                    ],
                )
            )
        if not tool.done(tag(arm)).is_file():
            continue
        result = read(tool.done(tag(arm)))
        cfg = config(arm)
        tested = trial.replay_data(tag(arm), cfg, name, FMT)
        if result["digest"] != digest(tested) or result["spec"] != cfg:
            raise ValueError("Changed Q4 outcome")
        research, routes, guard = tested
        _, paired, _ = pr.validate(guard, cfg["model"], "direct")
        successes[arm] = [
            trial.count_routes(routes),
            wins(research["Compact-example"]["supplied"]["rows"]),
            {key for key, hit in paired.items() if hit},
        ]
        for reference in ["source", drift.BASE] if arm in CORRECTIONS else ["source"]:
            if reference in successes and arm != reference:
                overlap.append(
                    row(
                        title(reference),
                        title(arm),
                        *transfer_counts(successes[reference], successes[arm]),
                    )
                )

        def units(data, mode, fp=cfg["model"]):
            _, pairs, _ = pr.validate(data, fp, mode)
            return [sum(pairs.values()), sum(g["correct"] for g in data["games"])]

        long = ["–", "–"]
        if (pr.destination(name, FMT, False) / "deliberating-complete.json").is_file():
            long = units(pr.checked(name, FMT, "deliberating")[0], "deliberating")
        outcomes.append(
            row(
                title(arm),
                f"{cfg['weights']['bytes']:,}",
                f"{sum(result['buffers'].values()):,.0f}",
                len(trial.count_routes(routes)),
                *units(guard, "direct"),
                *long,
                *[
                    len(wins(research[k][m]["rows"]))
                    for k, m in (
                        (tool.STANDARD, "independent"),
                        ("Compact-example", "independent"),
                        ("Compact-example", "supplied"),
                    )
                ],
            )
        )
    if not mapping and not outcomes:
        return []
    out = [
        "## Which activations should guide a smaller deployment?",
        "",
        "Start at the first 3.22B model. [Calibrate narrow feed-forward blocks](ACTIVATIONS.md#does-the-model-need-different-weights-once-it-starts-answering) with the last positions of each question or an equal number of model-generated positions. Each treatment also sees 8,192 common prose and chat tokens. Mixed averages both second moments with equal weights. It uses twice as many positions at half weight and was added after seeing the first trade-off. Each pair of columns gives mean total variation over 32 new questions, first at the end of the prompt and then after a generated prefix. Smaller values mean closer next-token predictions. Only models with verified intervention, reload and rollback appear.",
        "",
        "| Calibration and width | Parameters | Matched tokens | Early Q | Early work | Middle Q | Middle work | Late Q | Late work | All Q | All work |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *mapping,
        "",
    ]
    out += paired_differences()
    out += drift_report.report()
    if outcomes:
        out += [
            "### Can the smaller files answer without a supplied prefix?",
            "",
            "Each model runs from its Q4 file. Local function and Reference states are refits of the mixed 3,072-channel model. GPU MiB totals the reported model, cache and compute buffers for 24 slots during the tool test. Pairs and Games use 24 tokens per response. Long allows 768. Original and Short use independent research with different instructions. Reading supplies the evidence under the shorter instructions.",
            "",
            "| Model | File bytes | GPU MiB | Routes /288 | Pairs /112 | Games /24 | Long pairs /112 | Long games /24 | Original /24 | Short /24 | Reading /24 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *outcomes,
            "",
        ]
    if overlap:
        out += [
            "### Which correct decisions survived the smaller file?",
            "",
            "Match each case by ID under the same short limits on both Q4 files. For each test the first count is correct on both, the second was correct only before and the third is newly correct. New wins do not undo losses on other problems. Reading uses supplied sources under the shorter instructions. Pairs require both answers. The source file solved no independent research questions on this panel, so there are no source successes to track on that skill.",
            "",
            "| Before | After | Routes kept | Lost | New | Reading kept | Lost | New | Pairs kept | Lost | New |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *overlap,
            "",
        ]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=MODELS)
    parser.add_argument("mode", choices=("prepare", *pr.MODES))
    arg = parser.parse_args()
    run(arg.arm, arg.mode)
