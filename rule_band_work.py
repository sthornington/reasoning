"""Measure the larger teacher's high-budget tool decisions on the same static files."""

import math
import sys

import rule_joint_trial as t
from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read

MODE = "deliberating"
ROOT = t.bands.ROOT / "work"
ARMS = (
    "repeat",
    "cross010",
    "centered12",
    "loss12",
    "reverse12",
    "random12",
    "cross110",
    "low2",
    "local2",
    "chain2",
    "chain8",
)


def marker(k):
    if k not in ARMS:
        raise ValueError("Unexpected comparison")
    return ROOT / (k + ".json")


def job(k):
    from campaign import Work

    direct = t.job(k, "direct")
    return Work(
        "rule-band-work-" + k,
        marker(k),
        (*direct.command[:-3], "rule_band_work.py", k),
        (
            direct.marker,
            t.c.g.t.task.marker("teacher", MODE),
            t.c.g.marker("teacher", MODE),
        ),
    )


def target(task):
    return {
        "first": t.c.g.t.checked("teacher", task, keep_reading=True)[0],
        "second": t.c.g.checked("teacher", task)[0],
    }


def config(k, files):
    marker(k)
    direct = t.config(k, "direct", files)
    alternate = t.c.config(t.b.RAW, MODE)
    clean = t.c.config(t.b.RAW, "direct")
    if (
        {s for s in clean if clean[s] != alternate[s]} != {"mode", "budget"}
        or alternate["budget"] != 768
        or direct["budget"] != 24
    ):
        raise ValueError("Unmatched tool environments")
    return {**direct, "mode": MODE, "budget": 768, "role": "long-depth-" + k}


def checked(k, files, file=None):
    cfg = config(k, files)
    doc = read(marker(k) if file is None else file)
    data = doc["data"]
    if doc["config"] != cfg or doc["digest"] != digest(data):
        raise ValueError("Changed long tool record")
    scores = t.c.score(data, cfg)
    seconds = sum(data[key]["seconds"] for key in ("first", "second"))
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid elapsed time")
    return scores, (seconds, data["buffers"])


def run(k):
    ROOT.mkdir(exist_ok=True, parents=True)
    file = marker(k)
    origin = t.study(k)
    path = origin.path(k)
    files = origin.checked(k)
    cfg = config(k, files)
    t.checked(k, "direct", files)
    target(MODE)
    tmp = file.with_suffix(".partial.json")
    t.c.tools(k, MODE, cfg, output=tmp, model_path=path)
    if checksum(path) != cfg["model"] or cfg != config(k, files):
        raise ValueError("Model changed")
    checked(k, files, tmp)
    tmp.replace(file)
    print("Verified longer tool run", k)


def report(files):
    import rule_joint_report as r

    if not t.bands.DONE.exists():
        return []
    refs = {mode: target(mode) for mode in ("direct", MODE)}
    files = {**files, **t.read(t.isolate.DONE)["files"]}
    rows = []
    costs = []
    effect = []
    actions = []
    direct = {}
    for mode, budget in (("direct", 24), (MODE, 768)):
        reference = r.categories("direct", refs[mode])
        baseline = None
        for k in ("teacher", *ARMS):
            if k == "teacher":
                scores = refs[mode]
            else:
                if mode == "direct":
                    if not t.marker(k, mode).exists():
                        continue
                    scores, (seconds, usage) = t.checked(k, mode, files)
                else:
                    if not marker(k).exists():
                        continue
                    scores, (seconds, usage) = checked(k, files)
                source = t.marker(k, mode) if mode == "direct" else marker(k)
                actions.append(r.opening(f"{budget} {k}", read(source)["data"]))
                costs.append(
                    row(
                        budget,
                        k,
                        f"{files[k]['bytes']:,}",
                        f"{seconds:.2f}",
                        f"{sum(usage.values()):,.2f}",
                    )
                )
            values = r.categories("direct", scores)
            if k == "repeat":
                baseline = values
            both = []
            for label in ("All searches", "All readings"):
                won = values[label][1]
                teacher = reference[label][1]
                both.extend((len(won), len(won & teacher), len(teacher - won)))
                if mode == "direct":
                    direct[k, label] = won
                else:
                    old = direct[k, label]
                    if k == "teacher":
                        effect.append(
                            row(k, label, len(won - old), len(old - won), "–", "–")
                        )
                    else:
                        intact = baseline[label][1]
                        effect.append(
                            row(
                                k,
                                label,
                                len(won - old),
                                len(old - won),
                                len(won - intact),
                                len(intact - won),
                            )
                        )
            first = scores["first"]["first"] + len(scores["second"]["first"])
            rows.append(row(budget, k, first, *both))
    return [
        "### Which searches survive when the teacher can deliberate?",
        "",
        "The [matched policy comparison](ACTIVATIONS.md#does-the-student-retain-tool-use-when-the-teacher-has-time-to-think) uses the same 192 searches and 48 readings in each mode. The 24-token mode requests a direct answer. The 768-token mode allows deliberation. Both budgets are per action. First requires the prescribed tool and its argument. Kept and missed refer to the 120B teacher in the same mode. Repeat is the intact 3.22B file. These are offline tool tests.",
        "",
        "| Budget | File | First /192 | Search /192 | Kept | Missed | Read /48 | Kept | Missed |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The first two changes compare deliberation with direct answers on the same file. The last two compare each deliberating student with the intact deliberating student. These columns count cases, including cases the teacher missed.",
        "",
        "| File | Task | Mode gains | Mode losses | Gains over intact | Losses from intact |",
        "|---|---|---:|---:|---:|---:|",
        *effect,
        "",
        "Each student has 240 opening actions. Cutoff means the model exhausted the budget before giving a complete first action. The last three columns count parsed choices regardless of correctness.",
        "",
        "| Budget and file | Cutoff | Invalid | Database | Web | Answer |",
        "|---|---:|---:|---:|---:|---:|",
        *actions,
        "",
        "Seconds sum inference calls on this panel, excluding model load. Allocated server buffers include the model, context cache and compute buffers. These values exclude host memory. The number and length of actions vary.",
        "",
        "| Budget | File | Bytes | Seconds | Allocated MiB |",
        "|---:|---|---:|---:|---:|",
        *costs,
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
