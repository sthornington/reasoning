"""Replicate compact repairs at 24 tokens on a disjoint year with paired wording."""

import sys
from pathlib import Path

import dense_contrast_trial as transfer
import dense_survivor_trial as u
from binding_portable import checksum
from followups import row
from width_study import read

v, c, p, s = u.v, u.c, u.p, u.s
t = v.t
season = t.search.season
ROOT = u.ROOT / "year"
PARENT = c.PARENT
MODE = "year"
TASKS = ("Search", "Paired search", "Read")


edits = transfer.shared
CALIBRATED, REOPEN = "calibrated", "restore"
ADAPTERS = (CALIBRATED, *edits.ARMS, REOPEN)


def key(k, arm):
    if k not in u.LAYOUTS or arm not in (*u.ORDER, *ADAPTERS):
        raise ValueError("Invalid deployment")
    return k + "/" + arm


def source(k, arm):
    key(k, arm)
    if arm in u.ORDER:
        return u.marker(k, arm, v.TOOLS), u.path(k, arm)
    if arm in (CALIBRATED, REOPEN):
        return transfer.u.marker(k, transfer.f.LIVE, v.TOOLS), transfer.f.path(
            k, transfer.f.LIVE
        )
    return transfer.transfer.marker(k, arm, v.TOOLS), edits.adapter(k, arm)


def marker(k, arm):
    return ROOT / (key(k, arm).replace("/", "-") + ".json")


def config(name, mode):
    if mode != MODE:
        raise ValueError("Unknown panel")
    k, arm = name.split("/")
    marker(k, arm)
    cfg = t.config(PARENT, MODE)
    if arm in u.ORDER:
        src = u.config(name, v.TOOLS)
    elif arm in (CALIBRATED, REOPEN):
        src = transfer.u.config(transfer.u.key(k, transfer.f.LIVE), v.TOOLS)
    else:
        src = transfer.transfer.config(name, v.TOOLS)
    if (
        cfg["panel"] != MODE
        or cfg["mode"] != "direct"
        or cfg["budget"] != 24
        or season.config("teacher")["limit"] != cfg["budget"]
    ):
        raise ValueError("Changed budget or evaluation")
    if any(cfg[j] != c.setup()["reference"][j] for j in ("model", "adapter")):
        raise ValueError("Mismatched wider parent")
    prior = read(source(k, arm)[0])
    t.groups(prior, src)
    return {
        **cfg,
        "model": src["model"],
        "adapter": src["adapter"],
        "role": "repair-year-" + k + "-" + arm,
        "driver": checksum(Path(__file__)),
        "direct": prior["digest"],
        "teacher": read(season.marker("teacher"))["digest"],
    }


def checked(name, mode, file=None):
    k, arm = name.split("/")
    doc = read(file or marker(k, arm))
    scores = t.groups(doc, config(name, mode))
    if arm in (u.RESET, REOPEN):
        start = u.BASE if arm == u.RESET else CALIBRATED
        before = read(marker(k, start))
        t.groups(before, config(key(k, start), mode))
        if t.replay(doc, "direct") != t.replay(before, "direct"):
            raise ValueError("Changed actions on reopening")
    return scores


def run(k, arm):
    name = key(k, arm)
    dest = marker(k, arm)
    if dest.exists():
        return checked(name, MODE)
    t.checked(PARENT, MODE)
    season.checked("teacher")
    model = p.paths(k)[0]
    tool = source(k, arm)[1]
    cfg = config(name, MODE)
    if checksum(tool) != cfg["adapter"] or checksum(model) != cfg["model"]:
        raise ValueError("Changed deployment")
    t.evaluate(name, MODE, model, dest, tool, config, checked)


def jobs(shared=False):
    from campaign import Work

    for k in u.LAYOUTS:
        prev = t.marker(PARENT, MODE)
        reset = (
            transfer.transfer.marker(k, transfer.f.LIVE, v.TOOLS)
            if shared
            else u.marker(k, u.RESET, v.TOOLS)
        )
        for arm in ADAPTERS if shared else u.ORDER:
            dest = marker(k, arm)
            yield Work(
                "repair-year-" + k + "-" + arm,
                dest,
                (*c.d.job().command[:-2], "dense_repair_year.py", k, arm),
                (
                    prev,
                    source(k, arm)[0],
                    reset,
                    season.marker("teacher"),
                ),
            )
            prev = dest


def passes(scores):
    label = "Both Search"
    return all(
        len(scores[k, s.LEVEL][label]) > len(scores[k, s.LIVE][label])
        for k in u.LAYOUTS
    )


def compare(task, variant, baseline, live, wide, teacher):
    key = "Both " + task
    hits = variant[key]
    if hits != variant["Familiar " + task] & variant["Reworded " + task]:
        raise ValueError("Inconsistent paired results")
    return (
        len(variant["Familiar " + task]),
        len(variant["Reworded " + task]),
        len(hits),
        len(hits - baseline[key]),
        len(baseline[key] - hits),
        len(hits - live[key]),
        len(live[key] - hits),
        len(wide[key]),
        len(wide[key] - hits),
        len(teacher[key]),
        len(teacher[key] - hits),
        len(hits - teacher[key]),
    )


def levels_report():
    if not any(marker(k, s.LIVE).exists() for k in u.LAYOUTS):
        return []
    wide = t.checked(PARENT, MODE)
    raw = season.checked("teacher")[0]["teacher"]
    teacher = {
        key: values for key, (_, values) in t.search.year.other.categories(raw).items()
    }
    scores = {}
    rows = []
    costs = []
    for k in u.LAYOUTS:
        if not marker(k, s.LIVE).exists():
            continue
        for arm in u.ORDER:
            if marker(k, arm).exists():
                scores[k, arm] = checked(u.key(k, arm), MODE)
        for arm in u.ORDER:
            if (k, arm) not in scores:
                continue
            for task in TASKS:
                values = compare(
                    task,
                    scores[k, arm],
                    scores[k, u.BASE],
                    scores[k, s.LIVE],
                    wide,
                    teacher,
                )
                rows.append(row(k, arm, task, *values))
            result = read(marker(k, arm))["data"]
            seconds = sum(result[j]["seconds"] for j in ("first", "second"))
            costs.append(
                row(k, arm, f"{sum(result['buffers'].values()):,.2f}", f"{seconds:.2f}")
            )
    lines = [
        "### Does the simpler repair still help on different records?",
        "",
        "The [separate-year test](ACTIVATIONS.md#does-the-ordering-of-the-compact-repairs-transfer-to-different-evidence) uses new records and identifiers relative to the first two catalogs. All files and the 120B teacher get 24 tokens per action. The teacher is scored on immediate actions. Each wording includes 120 searches, 60 pairs of opposite questions about those searches and 24 reading controls.",
        "",
        "Both requires the same successes under each wording. Gained and Lost compare with the uncorrected layout. The next two columns compare with the paired fit on compact inputs. Wider and Teacher count reference successes. Missed counts reference successes absent from this file. Extra compares with the teacher.",
        "",
        "| Cut | Fit | Task | Familiar | Reworded | Both | Gained | Lost | Gained vs Live | Lost vs Live | Wider | Missed wider | Teacher | Missed teacher | Extra |",
        "|---|---|---|" + "---:|" * 12,
        *rows,
        "",
        "The same files were reloaded. Seconds sum generation time over both wordings.",
        "",
        "| Cut | Fit | Buffers MiB | Seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]
    if len(scores) == len(u.ORDER) * len(u.LAYOUTS):
        result = "passed" if passes(scores) else "failed"
        lines.extend(
            [
                f"The prediction that Levels would beat Live on searches solved under both wordings in both cuts {result}. Reopening the uncorrected files reproduced every original action.",
                "",
            ]
        )
    return lines


def wins(scores):
    return all(
        len(scores[k, edits.SHARED]["Both Search"]) > len(scores[k, arm]["Both Search"])
        for k in u.LAYOUTS
        for arm in ADAPTERS
        if arm not in (edits.SHARED, REOPEN)
    )


def shared_report():
    if not any(marker(k, CALIBRATED).exists() for k in u.LAYOUTS):
        return []
    wide = t.checked(PARENT, MODE)
    raw = season.checked("teacher")[0]["teacher"]
    target = {
        name: ids for name, (_, ids) in t.search.year.other.categories(raw).items()
    }
    outcomes = {}
    rows = []
    costs = []
    for k in u.LAYOUTS:
        for arm in ADAPTERS:
            file = marker(k, arm)
            if not file.exists():
                break
            actual = checked(key(k, arm), MODE)
            outcomes[k, arm] = actual
            start = outcomes[k, CALIBRATED]
            for task in TASKS:
                counts = compare(task, actual, start, start, wide, target)
                rows.append(row(k, arm, task, *counts[:5], *counts[7:]))
            data = read(file)["data"]
            costs.append(
                row(
                    k,
                    arm,
                    f"{sum(data['buffers'].values()):,.2f}",
                    f"{sum(data[j]['seconds'] for j in season.LABELS):.2f}",
                )
            )
    lines = [
        "### Do the four decision directions transfer to another year?",
        "",
        "The [fixed-weight replication](ACTIVATIONS.md#can-the-four-direction-repair-repeat-across-records-and-wording) has 120 searches in each wording, 60 pairs requiring both opposite decisions and 24 readings. Both requires success in both wordings. Every model including the 120B teacher has the same 24-token action budget. Gained and Lost compare with the recalibrated file. Missed counts reference successes lost in each comparison. Extra compares with the teacher.",
        "",
        "| Cut | Edit | Task | Familiar | Reworded | Both | Gained | Lost | Wider | Missed wider | Teacher | Missed teacher | Extra |",
        "|---|---|---|" + "---:|" * 10,
        *rows,
        "",
        "Allocated buffers and generation time cover one run over both wordings.",
        "",
        "| Cut | Edit | Buffers MiB | Seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]
    if len(outcomes) == len(ADAPTERS) * len(u.LAYOUTS):
        verdict = "passed" if wins(outcomes) else "failed"
        lines.extend(
            [
                f"The requirement to beat the starting file and all three controls on searches completed in both wordings in each layout {verdict}. The starting files replayed exactly.",
                "",
            ]
        )
    return lines


def report():
    return [*shared_report(), *levels_report()]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
