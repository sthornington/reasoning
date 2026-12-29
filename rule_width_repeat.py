"""Repeat identical channel restorations and test two paid swaps on Check."""

from collections import Counter
from statistics import fmean

import rule_width_files as files
import rule_width_mix_report as report_mix
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

m = files.mix
ROOT = files.ROOT / "repeat"
DONE = ROOT / "check.json"
SITES = (5, 7, 11, 17, 19, 20)
SWAPS = {"Read": (5, 7), "Product": (17, 20), "Both": (5, 7, 17, 20)}


def job():
    from campaign import Work

    return Work(
        "rule-width-repeat",
        DONE,
        ("./torch-run", "rule_width_repeat.py"),
        (files.DONE, m.DONE),
    )


def config():
    return {
        "version": 1,
        "selection": read(m.DONE)["digest"],
        "files": read(files.DONE)["digest"],
        "examples": m.old.r.PIN,
        "sites": list(SITES),
        "swaps": {k: list(v) for k, v in SWAPS.items()},
        "split": "check",
    }


def designs(x, y, adapted):
    if any(sorted([x[i], y[i]]) != [0, 18] for i in SITES):
        raise ValueError("Changed common channels")

    def histogram(z):
        return Counter((j in adapted, n) for j, n in enumerate(z))

    result = {}
    for key, which in SWAPS.items():
        if any(
            x[i] != n for i, n in zip(which, (0, 18) * (len(which) // 2), strict=True)
        ):
            raise ValueError("Wrong restoration direction")
        v = m.flip(x, y, which)
        if histogram(x) != histogram(v):
            raise ValueError("Unbalanced adapter or projection width")
        result[key] = v
    return result


def validate(study, original, plans):
    if set(study) != set(m.ENDS):
        raise ValueError("Missing budget")
    for size, names in m.ENDS.items():
        data = study[size]
        if data["layouts"] != designs(
            *(plans[k] for k in names), m.old.r.a.SITES
        ) or set(data["swaps"]) != set(SWAPS):
            raise ValueError("Incorrect swaps")
        for name, scan in zip(names, data["scans"], strict=True):
            m.validate_scan(scan, SITES)
            if scan["base"] != original["controls"][name]["check"]:
                raise ValueError("Different check baseline")
        for values in data["swaps"].values():
            m.validate(values)
    if (
        study["depth"]["swaps"]["Both"]
        != original["files"]["mix-depth-ranked"]["tests"]["check"]
    ):
        raise ValueError("Same combination failed to reproduce the physical file")


def checked(file=None):
    doc = read(file or DONE)
    study = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(study):
        raise ValueError("Changed replication")
    validate(study, files.records(), m.old.records()["layouts"])
    return study


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    original = files.checked()
    study = {}
    plans = m.old.records()["layouts"]
    source = m.old.r.SOURCE.checked()
    gg, src, sha, engine = m.load_model()
    fingerprint = m.q.m.base.fingerprint(engine.model)
    split = m.prepare(engine)["check"]
    with torch.no_grad():
        book = m.h.copies(engine, gg, source, all_masks=True)

        def evaluate(layout):
            with m.b.change(engine, book, layout):
                return m.measure(engine, split)

        if evaluate([0] * m.h.DEPTH) != original["controls"][m.WIDE]["check"]:
            raise ValueError("Different wider student")
        for size, (a, b) in m.ENDS.items():
            x, y = plans[a], plans[b]
            layouts = designs(x, y, m.old.r.a.SITES)
            scans = []
            for start, end in ((x, y), (y, x)):
                scans.append(
                    m.scan(engine, split, book, start, m.flip(start, end, SITES))
                )
                if evaluate(start) != scans[-1]["base"]:
                    raise ValueError("Changed response after intervention")
            print("Verified all six Check interventions", size, flush=True)
            swaps = {k: evaluate(v) for k, v in layouts.items()}
            study[size] = {"layouts": layouts, "scans": scans, "swaps": swaps}
            print("Measured fixed-cost combinations", size, flush=True)
        if evaluate([0] * m.h.DEPTH) != original["controls"][m.WIDE]["check"]:
            raise ValueError("Rollback failed")
    if (
        cfg != config()
        or checksum(src) != sha
        or m.q.m.base.fingerprint(engine.model) != fingerprint
    ):
        raise ValueError("Changed model or input")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(study), "data": study})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified interventions and paired exchanges on Check", flush=True)


def panels(rows):
    g = m.group(rows)
    return {
        key: [item for name in names for item in g[name]]
        for key, names in {
            "Products": ("Products",),
            "Database": ("Card", "Other", "Relevant"),
            "Web": ("Web", "Mismatch"),
            "Reading": ("Reading",),
            "Reasoning": m.b.SKILLS[2:],
        }.items()
    }


def changed(before, after, wide):
    a, b, w = (
        {j for j, (_, ok) in enumerate(values) if ok}
        for values in (before, after, wide)
    )
    return [
        len(before),
        len(a),
        len(b),
        len(b - a),
        len(a - b),
        len(w),
        len(b & w),
        len(w - b),
        f"{fmean(x[0] - y[0] for x, y in zip(after, before, strict=True)):+.3f}",
    ]


def interaction(base, reading, product, both):
    """Compare paid swaps on matched cases, including opposite changes that cancel."""
    effects = []
    new = lost = too_high = too_low = ties = 0
    for (h, h_ok), (a, a_ok), (b, b_ok), (ab, ab_ok) in zip(
        base, reading, product, both, strict=True
    ):
        predicted = a + b - h
        effects.append(ab - predicted)
        new += ab_ok and not (a_ok or b_ok or h_ok)
        lost += h_ok and a_ok and b_ok and not ab_ok
        too_high += predicted > 0 and not ab_ok
        too_low += predicted < 0 and ab_ok
        ties += predicted == 0
    return [
        len(effects),
        new,
        lost,
        too_high,
        too_low,
        ties,
        f"{fmean(effects):+.3f}",
        f"{fmean(map(abs, effects)):.3f}",
    ]


def interaction_lines(study):
    for size in m.ENDS:
        data = study[size]
        base = panels(data["scans"][0]["base"])
        swaps = [panels(data["swaps"][k]) for k in ("Read", "Product", "Both")]
        for skill, cases in base.items():
            yield row(size, skill, *interaction(cases, *(s[skill] for s in swaps)))


def swap_lines(study, original):
    wide = panels(original["controls"][m.WIDE]["check"])
    table = []
    for size in m.ENDS:
        data = study[size]
        samples = {
            "High": panels(data["scans"][0]["base"]),
            **{k: panels(v) for k, v in data["swaps"].items()},
        }
        for prev, post in (
            ("High", "Read"),
            ("High", "Product"),
            ("High", "Both"),
            ("Read", "Both"),
            ("Product", "Both"),
        ):
            for skill in wide:
                table.append(
                    row(
                        size,
                        prev,
                        post,
                        skill,
                        *changed(
                            samples[prev][skill], samples[post][skill], wide[skill]
                        ),
                    )
                )
    return table


def report():
    if not DONE.is_file():
        return []
    data = checked()
    summary = report_mix.restoration(data, m.old.records()["layouts"], replication=True)
    return summary + [
        "### Did paying for the restorations preserve the gain?",
        "",
        "Read moves 18 channel groups from layer 5 to 7 and Product moves 18 from 17 to 20. Both makes the two exchanges. The total number of weights, width histogram and adapter coverage stay fixed within each budget. Each pair of rows can be compared with the same change after moving the other groups. At the smaller budget Both had to reproduce the exported ranked file exactly.",
        "",
        "Wide counts the full student's successes. Kept and Lost wide count the same cases after the exchange. The other gains and losses compare the two named layouts directly. Gap is the mean change in the weakest required token margin. These are Check measurements with supplied prefixes. They cannot establish independent generation or retention of the larger teacher's reasoning.",
        "",
        "| Size | From | To | Task | Cases | Prior | After | Gains | Losses | Wide | Kept | Lost wide | Gap |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *swap_lines(data, files.records()),
        "",
        "### Were the two exchanges additive?",
        "",
        "Only both counts cases that passed solely when the exchanges were combined. Only failure counts the reverse. Predict the combined margin from the two individual margins minus the unchanged margin on the same case. False passes and false failures compare positive and negative predictions with actual outcomes. Zero predictions are listed separately. Error is observed minus predicted, averaged with and without taking absolute values. The weakest token can change between layouts, so disagreement alone cannot identify an interaction between neurons.",
        "",
        "| Size | Task | Cases | Only both | Only failure | False passes | False failures | Zero | Mean error | Mean absolute error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *interaction_lines(data),
        "",
    ]


if __name__ == "__main__":
    run()
