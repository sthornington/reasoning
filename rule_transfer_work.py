"""Matched 768-token tool trials with independent narrow and intact rollbacks."""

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
NARROW = (*trial.narrow.ARMS, trial.NARROW_RESET)
REPLAY = "local-replay"
LOCAL = (trial.local.PARENT, *trial.local.ARMS, REPLAY)
RESET = "back"
PROJECTION_BACK = "contrast-back"
PROJECTION = (trial.contrast.PARENT, *trial.contrast.ARMS, PROJECTION_BACK)
PACKED = (
    *LOCAL,
    *PROJECTION,
    *trial.pull.ARMS,
    *trial.sites.ARMS,
    *trial.slope.ARMS,
    *trial.calc.ARMS,
    *trial.tradeoff.ARMS,
    *trial.paired.ARMS,
    *trial.spaces.ARMS,
    *trial.math_guard.ARMS,
    *trial.compact.ARMS,
    *trial.compact_math.ARMS,
)
ARMS = (*SMALL, *FULL, *NARROW, *PACKED, RESET)
UNEDITED = (CUT, RESET, "bare", trial.NARROW_RESET)
COMPARE = {
    "self-short": (CUT,),
    "self-math": ("self-short", CUT),
    "after": ("plain",),
    "during": ("plain", "shuffled"),
    "sorted": ("plain", "matched", "magnitude"),
    "bare": ("during",),
    "slice": ("during", "bare"),
    "core": ("during", "bare"),
    "free": ("during", "bare", "core"),
    "shuffle": ("during", "bare", "core"),
    "shield": ("during", "bare", "slice", "core", "free", "shuffle"),
    trial.NARROW_RESET: ("bare",),
    trial.local.PARENT: ("during",),
    **trial.local.CONTROLS,
    REPLAY: (trial.local.PARENT,),
    trial.contrast.PARENT: ("during",),
    **{
        k: (
            trial.contrast.PARENT,
            "during",
            *(other for other in trial.contrast.ARMS if other != k),
        )
        for k in trial.contrast.ARMS
    },
    PROJECTION_BACK: (trial.contrast.PARENT,),
    **trial.pull.CONTROLS,
    **trial.sites.CONTROLS,
    **trial.slope.CONTROLS,
    **trial.calc.CONTROLS,
    **trial.tradeoff.CONTROLS,
    **trial.paired.CONTROLS,
    **trial.spaces.CONTROLS,
    **trial.math_guard.CONTROLS,
    **trial.compact.CONTROLS,
    **trial.compact_math.CONTROLS,
}


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Unknown trial")
    return ROOT / (arm + ".json")


def resolve(arm):
    return {REPLAY: trial.local.PARENT, PROJECTION_BACK: trial.contrast.PARENT}.get(
        arm, arm
    )


def source(arm):
    marker(arm)
    if arm in PACKED:
        return trial.marker(resolve(arm), "direct")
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
    if arm in trial.pull.ARMS:
        deps.extend(
            marker(k) for k in (trial.pull.PARENT, "during", trial.contrast.ARMS[0])
        )
    if arm in trial.slope.ARMS:
        deps.extend(marker(k) for k in (trial.slope.PARENT, "during"))
    if arm in trial.calc.ARMS:
        deps.extend(marker(k) for k in (trial.calc.PARENT, "during"))
    if arm in trial.tradeoff.ARMS:
        deps.extend(marker(k) for k in (trial.tradeoff.PARENT, "during"))
    if arm in trial.paired.ARMS:
        deps.extend(marker(k) for k in (trial.paired.PARENT, "during"))
    if arm in trial.compact.ARMS:
        deps.append(marker("during"))
    for study in (trial.spaces, trial.math_guard, trial.compact_math):
        if arm in study.ARMS:
            deps.extend(marker(k) for k in (study.PARENT, "during"))
    if arm in trial.sites.ARMS:
        deps.extend(marker(k) for k in (trial.sites.PARENT, "during", *trial.pull.ARMS))
    if arm in PROJECTION:
        deps.append(marker("during"))
        if arm != trial.contrast.PARENT:
            deps.append(marker(trial.contrast.PARENT))
        if arm == PROJECTION_BACK:
            deps.extend(marker(k) for k in trial.contrast.ARMS)
    if arm in LOCAL:
        deps.append(marker("during"))
        if arm != trial.local.PARENT:
            deps.append(marker(trial.local.PARENT))
        if arm == REPLAY:
            deps.extend(marker(k) for k in trial.local.ARMS)
    if arm in NARROW:
        deps.append(marker(trial.narrow.PARENT))
        if arm == trial.NARROW_RESET:
            deps.extend(marker(k) for k in trial.narrow.ARMS)
        elif arm != "bare":
            deps.append(marker("bare"))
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
    if arm in PACKED:
        name = resolve(arm)
        study, _ = trial.family(name)
        return study.model(name), study.path(name)
    if arm in SMALL:
        return m.large.path(CUT), None if arm == CUT else short.fit.path(CUT, arm)
    if arm in NARROW:
        return trial.narrow.MODEL, None if arm in UNEDITED else trial.narrow.path(arm)
    model = m.layer_trial.file_info(trial.anchor.MODEL)[0]
    return model, None if arm == RESET else trial.family(arm)[0].path(arm)


def original():
    return read(t.isolate.DONE)["files"]


def direct(arm):
    if arm in PACKED:
        return trial.checked(resolve(arm), "direct")[0]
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
    marker(arm)
    if arm in PACKED:
        name = resolve(arm)
        owner, _ = trial.family(name)
        record = owner.records()["files"][name]
        if any(
            plan[k] != record[j]
            for k, j in (
                ("widths", "widths"),
                ("model", "model"),
                ("adapter", "sha256"),
            )
        ):
            raise ValueError("Wrong local deployment")
    if arm in NARROW:
        cut = trial.narrow
        if plan["model"] != cut.cut.checked(cut.BASE)["sha256"] or plan["widths"] != [
            cut.cut.WIDTH
        ] * len(cut.LAYERS):
            raise ValueError("Different reduced deployment")
    if (
        plan["mode"] != "direct"
        or plan["budget"] != 24
        or reference["budget"] != 768
        or reference["mode"] != work.MODE
        or any(
            plan[k] != reference[k]
            for k in ("runtime", "batch", "sources", "first", "second")
        )
        or (
            arm not in (*SMALL, *NARROW, *PACKED)
            and plan["model"] != reference["model"]
        )
        or bool(plan.get("adapter")) != (arm not in UNEDITED)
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
    if arm in (REPLAY, PROJECTION_BACK):
        checked(resolve(arm))
        if replay_count(read(marker(resolve(arm)))["data"], data):
            raise ValueError("Changed parent after local reconstruction")
    if arm == trial.NARROW_RESET:
        checked("bare")
        if replay_count(read(marker("bare"))["data"], data):
            raise ValueError("Narrow rollback changed actions")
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
    import rule_transfer_fork
    import rule_transfer_pairs as pairs
    import rule_transfer_stop
    from rule_anchor_report import contrasts, table
    from rule_joint_report import categories, opening

    done = [name for name in ARMS if marker(name).exists()]
    if not done:
        return []
    goal = categories("direct", work.target(work.MODE))
    records = [
        (
            "120B",
            24,
            pairs.teacher("direct"),
            categories("direct", work.target("direct")),
        ),
        ("120B", 768, pairs.teacher(work.MODE), goal),
    ]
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
            notes += [
                f"After removing all edits, {changed} of 240 action sequences differed from the intact reference.",
                "",
            ]
        if name == trial.NARROW_RESET:
            notes += [
                "The narrower model replayed all 240 action sequences after removing the repairs.",
                "",
            ]
        if name == PROJECTION_BACK:
            notes += [
                "After the signed projection trials, reloading Half High reproduced all 240 action histories at 768 tokens per action.",
                "",
            ]
        if name == REPLAY:
            notes += [
                "Reloading the original isolated allocation after the three local repairs reproduced all 240 long-budget action histories.",
                "",
            ]
        actions.append(opening(name, data))
        earlier = categories("direct", small)
        short_record = read(source(RESET if name == "intact" else name))["data"]
        records.extend(
            ((name, 24, short_record, earlier), (name, 768, data, scores[name]))
        )
        values = []
        for field in fields:
            old, new = earlier[field][1], scores[name][field][1]
            values.extend((len(old), len(new), len(new - old), len(old - new)))
        costs.append(row(name, *values, f"{secs:.2f}", f"{sum(buffers.values()):,.2f}"))
    for name in trial.ARMS:
        if name not in done and source(name).exists():
            short_scores = categories("direct", direct(name))
            records.append((name, 24, read(source(name))["data"], short_scores))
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
        "The [width comparison](ACTIVATIONS.md#does-the-narrower-model-follow-the-evidence-when-allowed-to-deliberate) uses 6,144 channels in each layer. Bare has no repair. Slice restricts During to surviving channels. Core repairs native calculations. Free, Shield and Shuffle add the transfer repair with different protection.",
        "",
        *(
            [
                "The [signed projections](ACTIVATIONS.md#does-the-signed-projection-survive-deliberation) use Half High as their common starting file. Compare the same teacher successes at the longer budget and count losses separately.",
                "",
            ]
            if set(done).intersection(PROJECTION)
            else []
        ),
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
        *pairs.report(records),
        *pairs.route_report(records, PROJECTION),
        *pairs.settings(records, PROJECTION),
        *rule_transfer_stop.report(),
        *rule_transfer_fork.report(),
    ]


if __name__ == "__main__":
    run(sys.argv[1])
