"""Check block and projection deletions on different evidence with matched wordings."""

import math
import sys

import rule_joint_trial as trial
import rule_tool_general as other
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = trial.ROOT / "year"
SPECIAL = ("repeat", "minus14", "minus19", "ffn14", "ffn19", "attn14", "attn19")
REPAIRS = tuple(
    kind + str(n)
    for n in trial.protect.DEPTHS
    for kind in ("low", "local", "chain", "joint", "high")
)
ARMS = (
    *SPECIAL,
    *REPAIRS,
    *trial.crossed.ARMS,
    *trial.bands.ARMS,
    *trial.factor.ARMS,
    *trial.span.ARMS,
    *trial.cube.ARMS,
    *trial.eleven.ARMS,
    *trial.steps.ARMS,
    *trial.sequence.ARMS,
    *trial.requests.ARMS,
    *trial.larger.ARMS,
)


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Unknown year trial")
    return ROOT / (arm + ".json")


def job(arm):
    from campaign import Work

    prior = trial.job(arm, "direct")
    return Work(
        f"rule-joint-year-{arm}",
        marker(arm),
        (*prior.command[:-3], "rule_joint_year.py", arm),
        (prior.marker, other.season.marker("teacher")),
    )


def config(arm, files):
    marker(arm)
    meta = other.season.config("teacher")
    return {
        "version": 1,
        "model": files[arm]["sha256"],
        "mode": "direct",
        "batch": trial.c.g.e.pr.BATCH,
        "runtime": trial.c.m.runtime.checked(),
        "seal": meta["seal"],
        "budget": meta["limit"],
    }


def values(data):
    if set(data) != {"first", "second", "buffers"} or set(data["buffers"]) != {
        "model",
        "KV",
        "compute",
    }:
        raise ValueError("Missing year costs")
    raw = {k: data[k] for k in other.season.LABELS}
    if not all(
        0 < x < math.inf
        for x in (*data["buffers"].values(), *(s["seconds"] for s in raw.values()))
    ):
        raise ValueError("Invalid measurements")
    return other.season.scores(raw, other.season.b.load())


def checked(arm, files):
    doc = read(marker(arm))
    if config(arm, files) != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Altered year record")
    return values(doc["data"])


def run(arm):
    ROOT.mkdir(parents=True, exist_ok=True)
    study = trial.study(arm)
    files = study.checked(arm)
    path = study.path(arm)
    cfg = config(arm, files)
    file = marker(arm)
    data = other.collect_evidence(path, cfg, file.with_suffix(".log"))
    values(data)
    if checksum(path) != cfg["model"] or cfg != config(arm, files):
        raise ValueError("Changed deployment")
    write(file, {"config": cfg, "digest": digest(data), "data": data})
    checked(arm, files)
    print("Verified", arm)


def report():
    active = [k for k in ARMS if marker(k).exists()]
    if "repeat" not in active:
        return []
    teacher = other.season.checked("teacher")[0]["teacher"]
    paired = other.categories(teacher)
    rows, checks = [], []
    base = None
    for arm in ("teacher", *active):
        if arm == "teacher":
            raw = teacher
        else:
            if arm in trial.chain.ARMS:
                rec = read(trial.chain.marker(trial.chain.ARMS[arm]))
                if digest(rec["data"]) != rec["digest"]:
                    raise ValueError("Repair metadata changed")
                files = rec["data"]["files"]
            else:
                files = read(trial.study(arm).DONE)["files"]
            raw = checked(arm, files)
        scored = other.categories(raw)
        if arm == "repeat":
            base = scored
        for label in ("Familiar", "Reworded", "Both"):
            search = label + " Search"
            reading = label + " Read"
            a = scored[search][1]
            b = scored[reading][1]
            rows.append(
                row(
                    arm,
                    label,
                    len(a),
                    len(paired[search][1] & a),
                    len(paired[search][1] - a),
                    len(b),
                    len(paired[reading][1] & b),
                    len(paired[reading][1] - b),
                )
            )
            if base is not None:
                calls = [raw[k]["first"] for k in other.season.LABELS]
                n = (
                    len(calls[0] & calls[1])
                    if label == "Both"
                    else len(calls[int(label == "Reworded")])
                )
                original = base[search][1]
                checks.append(
                    row(
                        arm,
                        label,
                        n,
                        len(a - original),
                        len(original - a),
                        len(a & original),
                    )
                )
    return [
        "### Does the result repeat with a different evidence year?",
        "",
        "The [second catalog](ACTIVATIONS.md#do-the-single-block-findings-transfer-to-other-records) has new records, months, topics and card numbers relative to the initial comparison. Each wording covers the same 120 searches and 24 readings with a limit of 24 tokens per action. Both requires success on the same case under both wordings. The teacher uses these same rules. Kept and missed partition the teacher’s successes for that row.",
        "",
        "| Model | Wording | Minimal /120 | Kept | Missed | Reading /24 | Kept | Missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "First counts the prescribed tool and argument. Gained, lost and retained refer to completed minimal searches relative to the intact rerun in the same wording.",
        "",
        "| Model | Wording | First /120 | Gained | Lost | Retained |",
        "|---|---|---:|---:|---:|---:|",
        *checks,
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
