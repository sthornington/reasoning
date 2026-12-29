"""Matched 768-token tool trials with the native adapter path and intact rollback."""

import math
import sys

import rule_anchor_trial as trial
import rule_band_work as work
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

short, m, t = trial.prior, trial.anchor.m, work.t
ROOT = m.ROOT / "deliberating"
CUT = "sequence4"
SMALL = (CUT, "self-short", "self-math")
FULL = ("plain", "after", "during", "shuffled", "sorted", "matched", "magnitude")
RESET = "back"
ARMS = (*SMALL, *FULL, RESET)
COMPARE = {
    "self-short": (CUT,),
    "self-math": ("self-short", CUT),
    "after": ("plain",),
    "during": ("plain", "shuffled"),
    "sorted": ("plain", "matched", "magnitude"),
}


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Unknown trial")
    return ROOT / (arm + ".json")


def source(arm):
    marker(arm)
    if arm == RESET:
        return t.marker("repeat", "direct")
    if arm == CUT:
        return t.marker(CUT, "direct")
    if arm in SMALL:
        return short.marker(CUT, arm, "direct")
    return trial.marker(arm, "direct")


def job(arm):
    from campaign import Work

    ref = work.job("repeat")
    deps = [source(arm), ref.marker, *ref.requires]
    if arm == RESET:
        deps.extend(marker(k) for k in ARMS if k != RESET)
    return Work(
        "rule-transfer-work-" + arm,
        marker(arm),
        (*ref.command[:-2], "rule_transfer_work.py", arm),
        tuple(deps),
    )


def files(arm):
    marker(arm)
    if arm in SMALL:
        return m.large.path(CUT), None if arm == CUT else short.fit.path(CUT, arm)
    model = m.layer_trial.file_info(trial.anchor.MODEL)[0]
    return model, None if arm == RESET else trial.family(arm)[0].path(arm)


def original():
    return read(t.isolate.DONE)["files"]


def direct(arm):
    if arm in (CUT, RESET):
        return t.checked(
            CUT if arm == CUT else "repeat",
            "direct",
            read(m.large.DONE)["files"] if arm == CUT else original(),
        )[0]
    if arm in SMALL:
        return short.checked(CUT, arm, "direct")[0]
    return trial.checked(arm, "direct")[0]


def prepare(arm, plan, reference):
    if (
        plan["mode"] != "direct"
        or plan["budget"] != 24
        or reference["budget"] != 768
        or reference["mode"] != work.MODE
        or any(
            plan[k] != reference[k]
            for k in ("runtime", "batch", "sources", "first", "second")
        )
        or (arm not in SMALL and plan["model"] != reference["model"])
        or bool(plan.get("adapter")) != (arm not in (CUT, RESET))
    ):
        raise ValueError("Unmatched tool evaluation")
    return {
        **plan,
        "role": "transfer-deliberating-" + arm,
        "mode": work.MODE,
        "budget": 768,
        "adapter": plan.get("adapter"),
    }


def config(arm):
    base = work.config("repeat", original())
    direct(arm)
    doc = read(source(arm))
    return {**prepare(arm, doc["config"], base), "direct_record": digest(doc)}


def score(data, cfg):
    if cfg["adapter"]:
        return trial.live.results("direct", data, cfg)
    return t.c.score(data, cfg)


def checked(arm, path=None):
    cfg = config(arm)
    doc = read(path or marker(arm))
    data = doc["data"]
    if doc["config"] != cfg or digest(data) != doc["digest"]:
        raise ValueError("Changed long-budget result")
    result = score(data, cfg)
    seconds = sum(data[k]["seconds"] for k in ("first", "second"))
    if not 0 < seconds < math.inf:
        raise ValueError("Missing time")
    return result, (seconds, data["buffers"])


def replay_count(reference, current):
    total = 0
    for key, n in (("first", 96), ("second", 144)):
        left, right = reference[key]["rows"], current[key]["rows"]
        if len(left) != n or len({x["uid"] for x in left}) != n:
            raise ValueError("Incomplete rollback")
        for a, b in zip(left, right, strict=True):
            if a["uid"] != b["uid"]:
                raise ValueError("Different cases")
            total += a["actions"] != b["actions"]
    return total


def run(arm):
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(arm)
    model, adapter = files(arm)
    work.target(work.MODE)
    work.checked("repeat", original())
    out = marker(arm)
    tmp = out.with_suffix(".pending.json")
    if checksum(model) != cfg["model"]:
        raise ValueError("Wrong file")
    data = trial.live.collect(
        cfg["role"],
        "direct",
        model,
        cfg,
        adapter,
        out.with_suffix(".log"),
        mode=work.MODE,
    )
    if checksum(model) != cfg["model"] or cfg != config(arm):
        raise ValueError("Changed file or adapter")
    if arm == RESET:
        print(
            "Changed action sequences",
            replay_count(read(work.marker("repeat"))["data"], data),
        )
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    result, _ = checked(arm, tmp)
    tmp.replace(out)
    print(
        "Verified",
        arm,
        {k: len(x[1]) for k, x in t.b.categories("direct", result).items()},
    )


def report():
    from rule_anchor_report import contrasts, table
    from rule_joint_report import categories, opening

    done = [name for name in ARMS if marker(name).exists()]
    if not done:
        return []
    goal = categories("direct", work.target(work.MODE))
    base, cost = work.checked("repeat", original())
    scores = {"intact": categories("direct", base)}
    actions = []
    costs = []
    comparisons = []
    fields = ("All searches", "All readings")
    notes = []
    reference = read(work.marker("repeat"))["data"]
    for name in ("intact", *done):
        if name == "intact":
            data = reference
            secs, buffers = cost
            small = direct(RESET)
        else:
            data = read(marker(name))["data"]
            outcome, (secs, buffers) = checked(name)
            scores[name] = categories("direct", outcome)
            small = direct(name)
        if name == RESET:
            changed = replay_count(reference, data)
            notes = [
                f"After removing all edits, {changed} of 240 action sequences differed from the intact reference.",
                "",
            ]
        actions.append(opening(name, data))
        earlier = categories("direct", small)
        values = []
        for field in fields:
            old, new = earlier[field][1], scores[name][field][1]
            values.extend((len(old), len(new), len(new - old), len(old - new)))
        costs.append(row(name, *values, f"{secs:.2f}", f"{sum(buffers.values()):,.2f}"))
    for arm in done:
        for control in ("intact", *COMPARE.get(arm, ())):
            if control in scores:
                comparisons.extend(
                    contrasts(
                        "768", arm, control, goal, scores[control], scores[arm], fields
                    )
                )
    return [
        "### Can the transferred student deliberate through complete searches?",
        "",
        "The [longer tool test](ACTIVATIONS.md#do-the-transfer-gains-survive-a-stronger-teacher-comparison) gives the 120B teacher and students the same instruction and up to 768 tokens per action. The teacher completed 188 searches and 48 readings in the two offline catalogs. The intact reference is the same deployed file before training. Back repeats it after the adapter trials. Sequence4 removes four blocks without repair.",
        "",
        *table(comparisons),
        "Each row below compares the student's own 24-token direct and 768-token deliberation results. Gains and losses count changes on the very same questions. The prompt and the budget both change. Elapsed inference time and server buffers cover the longer run.",
        "",
        "| File | Search 24 | Search 768 | Gained | Lost | Read 24 | Read 768 | Gained | Lost | Seconds | MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
        "The first attempted action across all 240 prompts can reveal whether the model exhausts the budget before calling a tool.",
        "",
        "| File | Cutoff | Invalid | Database | Web | Answer |",
        "|---|---:|---:|---:|---:|---:|",
        *actions,
        "",
        *notes,
    ]


if __name__ == "__main__":
    run(sys.argv[1])
