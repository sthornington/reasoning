"""Interactive follow-up to the fixed-record command intervention."""

import argparse
import asyncio

import route_commands as trial
import route_suffix as suffix
from binding_portable import BINS, checksum
from evaluate_gguf import check_template
from followups import row, wins
from inquiry import write
from mac_core import server
from policy_public import label as student
from research_trial import OUT, SYSTEM, assess, serve_engine
from skills_probe import LAB, digest
from tool_names import run_session
from width_study import read

ROOT = OUT / "route-instructions"
MODES = ("independent", "supplied")
PORTABLE = {
    "base-q4": "base",
    "fit-q4": trial.FIT,
    "base-bf16": "base",
    "fit-bf16": trial.FIT,
}


def precision(key):
    if key not in PORTABLE:
        raise ValueError("Unknown portable comparison")
    return "BF16" if key.endswith("-bf16") else suffix.FMT


MODELS = {
    **trial.MODELS,
    **{
        tag: trial.MODELS[source]
        + (" BF16 GGUF" if precision(tag) == "BF16" else " Q4")
        for tag, source in PORTABLE.items()
    },
}
STANDARD = "Original-example"


def instructions():
    forms = {}
    for p in trial.prompts():
        k = p.condition[0] + ("-example" if p.condition[1] else "-plain")
        if forms.setdefault(k, p.system) != p.system:
            raise ValueError("Unmatched instructions")
    if len(set(forms.values())) != 4 or forms[STANDARD] != SYSTEM:
        raise ValueError("Missing original replay")
    return forms


def model(key):
    if key == "teacher":
        return key
    return trial.name(key) if key == "high" else trial.label(trial.SEED, key)


def setup(key):
    ref = read(OUT / "teacher/independent.json")
    if key in PORTABLE:
        arm = PORTABLE[key]
        suffix.checked(arm, suffix.FMT)
        info = suffix.spec(arm, suffix.FMT)["weights"]
        if precision(key) == "BF16":
            parent = suffix.export_info(model(arm), "BF16")
            if (
                parent["sha256"] != info["bf16"]
                or parent["source"] != info["source"]
                or parent["parameters"] != info["parameters"]
            ):
                raise ValueError("Wrong BF16 source")
            info = parent
        spec = {"model": info["sha256"], "weights": info, "slots": suffix.SLOTS}
    else:
        spec = {"model": trial.identity(key)}
    return {
        **spec,
        "snapshot": ref["digest"],
        "instructions": digest(instructions()),
        "budget": trial.LIMIT,
    }


def done(key):
    return ROOT / key / "complete.json"


async def compare(engine, key, cfg):
    from mcp_client import connect

    async with connect() as call:
        for k, system in instructions().items():
            await assess(
                engine,
                call,
                ROOT.relative_to(OUT) / key / k,
                instructions=system,
                snapshot=cfg["snapshot"],
                include_staged=False,
            )


def verify(key, cfg):
    if cfg != setup(key):
        raise ValueError("Changed model or evidence")
    return verify_log(key, cfg)


def verify_log(key, cfg):
    ref = read(OUT / "teacher/independent.json")
    ids = [r["uid"] for r in ref["rows"]]
    if (
        len(ids) != 24
        or len(set(ids)) != 24
        or cfg["snapshot"] != ref["digest"]
        or cfg["instructions"] != digest(instructions())
        or cfg["budget"] != trial.LIMIT
        or read(ROOT / key / "plan.json") != cfg
    ):
        raise ValueError("Changed model, evidence or questions")
    result = {}
    for k in instructions():
        result[k] = {}
        for mode in MODES:
            d = read(ROOT / key / k / (mode + ".json"))
            if (
                [r["uid"] for r in d["rows"]] != ids
                or d.get("limit", 24) != 24
                or any(
                    any(
                        type(s[v]) is not bool
                        for v in ("facts", "web", "correct", "done")
                    )
                    or (s["correct"] and not (s["done"] and s["facts"] and s["web"]))
                    for s in d["rows"]
                )
                or (k == STANDARD and d["digest"] != cfg["snapshot"])
            ):
                raise ValueError("Invalid evidence or command log")
            result[k][mode] = d
        if result[k]["independent"]["digest"] != result[k]["supplied"]["digest"]:
            raise ValueError("Unmatched source snapshots")
    if len({v["independent"]["digest"] for v in result.values()}) != len(result):
        raise ValueError("Reused instructions")
    return result


def standalone(key, config):
    f = LAB / model(PORTABLE[key]) / "portable" / (precision(key) + ".gguf")

    def check():
        if (
            f.stat().st_size != config["weights"]["bytes"]
            or checksum(f) != config["model"]
        ):
            raise RuntimeError("Standalone model changed")

    check()
    with (
        (ROOT / key / "server.log").open("a") as log,
        server(f, str(BINS / "llama-server"), slots=config["slots"], log=log) as engine,
    ):
        check_template(engine)
        asyncio.run(compare(engine, key, config))
    check()


def run(key):
    config = setup(key)
    f = ROOT / key / "plan.json"
    if f.exists() and read(f) != config:
        raise ValueError("Modified intervention on resume")
    write(f, config)
    if key in PORTABLE:
        standalone(key, config)
    else:
        cmd = (
            [
                "./vllm-run",
                "memory_watch.py",
                "route_interactive.py",
                "teacher",
                "--worker",
            ]
            if key == "teacher"
            else ["./torch-run", "policy_public.py", model(key), "--worker"]
        )
        run_session(key, config, compare, command=cmd)
    log = verify(key, config)
    write(done(key), {"plan": config, "results": digest(log)})


def jobs():
    from campaign import Work

    for key in MODELS:
        deps = (OUT / "teacher/independent.json",)
        cmd = (".local/research-tools/bin/python", "-u", "route_interactive.py", key)
        if key in PORTABLE:
            arm = PORTABLE[key]
            deps += (suffix.done(arm, suffix.FMT), done(arm))
            if precision(key) == "BF16":
                deps += (done(key.replace("-bf16", "-q4")),)
            cmd = (
                "flock",
                ".local/gpu.lock",
                cmd[0],
                "-u",
                "memory_watch.py",
                "route_interactive.py",
                key,
            )
        elif key != "teacher":
            deps += (trial.file(key), OUT / student(model(key)) / "complete.json")
        yield Work(
            "route-interactive-" + key,
            done(key),
            cmd,
            deps,
        )


def stability(group):
    """Score the same questions across phrasings without treating repeats as independent."""
    wins_by_prompt = {}
    paired = {}
    for k, arms in group.items():
        rows = arms["independent"]["rows"]
        if {r["uid"] for r in rows} != {
            f"{i}-{j}" for i in range(12) for j in range(2)
        } or len(rows) != 24:
            raise ValueError("Unmatched exhibits")
        wins_by_prompt[k] = wins(rows)
        paired[k] = wins(rows, paired=True)
    if set(group) != set(instructions()):
        raise ValueError("Missing instruction condition")
    always = set.intersection(*wins_by_prompt.values())
    ever = set.union(*wins_by_prompt.values())
    return always, ever - always, set.intersection(*paired.values())


def comparison(x, y):
    from statistics import mean

    from condition_report import interval

    diffs = [
        50 * sum((f"{i}-{j}" in x) - (f"{i}-{j}" in y) for j in (0, 1))
        for i in range(12)
    ]
    return len(x & y), len(y - x), len(x - y), f"{mean(diffs):+.2f}", interval(diffs)


def robustness(data):
    stable = []
    effects = []
    target = None
    if "teacher" in data:
        mandatory, variable, _ = stability(data["teacher"])
        target = mandatory | variable
    for key, group in data.items():
        always, changed, pairs = stability(group)
        ever = always | changed
        shared = (
            ["–", "–"] if target is None else [len(ever & target), len(target - ever)]
        )
        stable.append(
            row(
                MODELS[key],
                len(always),
                len(changed),
                24 - len(always) - len(changed),
                len(pairs),
                *shared,
            )
        )
        ref = {
            "high": trial.FIT,
            trial.FIT: "base",
            "fit-q4": "base-q4",
            "fit-bf16": "base-bf16",
        }.get(key)
        if ref not in data:
            continue
        for k, run in group.items():
            other = data[ref][k]["independent"]
            if run["independent"]["digest"] != other["digest"]:
                raise ValueError("Different evidence for paired comparison")
            x, y = wins(run["independent"]["rows"]), wins(other["rows"])
            effects.append(
                row(MODELS[key], MODELS[ref], *k.split("-"), *comparison(x, y))
            )
    return [
        "### Which answers survive every wording?",
        "",
        "Always, Sometimes and Never count the same 24 decisions across all four instructions. All pairs requires both comparisons for an exhibit to be correct under every wording. The last two columns start from all decisions the teacher solved at least once. They count how many the student solved at least once and how many it never solved. This gives each model four attempts and can overstate performance on a single request.",
        "",
        "| Model | Always | Sometimes | Never | All pairs | Teacher successes matched | Missed every time |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *stable,
        "",
        *(
            [
                "Hold the instructions and runtime fixed and change only the weights. Net is the difference in percentage points. Exploratory 95% intervals resample 12 exhibits 2,000 times, preserving both questions together. The small sample cannot establish equivalence.",
                "",
                "| Model | Reference | Instructions | Example | Kept | Lost | Gained | Net | 95% interval |",
                "|---|---|---|---|---:|---:|---:|---:|---|",
                *effects,
                "",
            ]
            if effects
            else []
        ),
    ]


def report():
    rows = []
    exports = []
    formats = []
    data = {}
    for key in MODELS:
        if not done(key).is_file():
            continue
        cfg = setup(key)
        data[key] = verify(key, cfg)
        if read(done(key)) != {"plan": cfg, "results": digest(data[key])}:
            raise ValueError("Changed research replay")
    if not data:
        return []
    for key, group in data.items():
        for k, run in group.items():
            ref = group[STANDARD]["independent"]["rows"]
            active = run["independent"]["rows"]
            x, y = wins(active), wins(ref)
            paired = wins(active, paired=True)
            if key in PORTABLE:
                native = data[PORTABLE[key]][k]["independent"]
                if native["digest"] != run["independent"]["digest"]:
                    raise ValueError("Different native evidence")
                native_hits = wins(native["rows"])
                if precision(key) == "BF16":
                    q4 = data[key.replace("-bf16", "-q4")][k]["independent"]
                    if q4["digest"] != native["digest"]:
                        raise ValueError("Unmatched GGUF replays")
                    q4wins = wins(q4["rows"])
                    formats.append(
                        row(
                            MODELS[PORTABLE[key]],
                            *k.split("-"),
                            len(x),
                            len(q4wins),
                            len(x & q4wins),
                            len(x - q4wins),
                            len(q4wins - x),
                        )
                    )
                exports.append(
                    row(
                        MODELS[key],
                        *k.split("-"),
                        len(native_hits),
                        len(x),
                        len(x & native_hits),
                        len(native_hits - x),
                        len(x - native_hits),
                    )
                )
            common = ["–"] * 3
            if "teacher" in data:
                teacher = data["teacher"][k]["independent"]
                if teacher["digest"] != run["independent"]["digest"]:
                    raise ValueError("Unmatched teacher conditions")
                t = wins(teacher["rows"])
                common = [
                    len(x & t),
                    len(t - x),
                    len(paired & wins(teacher["rows"], paired=True)),
                ]
            rows.append(
                row(
                    MODELS[key],
                    *k.split("-"),
                    sum(
                        r["facts"]
                        and len(h := r["history"].splitlines()) == 2
                        and h[0] == h[1]
                        for r in active
                    ),
                    sum(r["facts"] and r["web"] for r in active),
                    len(x),
                    len(paired),
                    len(wins(run["supplied"]["rows"])),
                    len(x - y),
                    len(y - x),
                    *common,
                )
            )
    return [
        "### Can shorter instructions help the model use both tools on its own?",
        "",
        "In this [interactive replay](ACTIVATIONS.md#can-clearer-instructions-restore-autonomous-evidence-use), the student must request the two sources itself. Repeat counts a second identical catalog card after a correct first request. Both counts tasks with both correct records. Correct requires the decision and both citations. Supplied bypasses retrieval. Pairs requires both comparisons correct on an exhibit. There are 24 decisions and 12 pairs. This uses the same development cases that motivated the test.",
        "",
        "Plain omits the example of the final answer. Gained and Lost compare with the same model under Original with the example. Kept, Missed and Pairs kept compare with the direct teacher using identical instructions. A dash indicates that the matching reference is pending.",
        "",
        "| Model | Instructions | Example | Repeat | Both | Correct | Pairs | Supplied | Gained | Lost | Kept | Missed | Pairs kept |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *(
            [
                "Compare native generation with the corresponding standalone GGUF file on 24 independent decisions. BF16 GGUF changes the runtime at the original precision. Q4 changes both the runtime and the precision.",
                "",
                "| Model | Instructions | Example | Native | GGUF | Kept | Lost | Gained |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *exports,
                "",
            ]
            if exports
            else []
        ),
        *(
            [
                "Hold the runtime fixed. Compare each Q4 file to its own BF16 source on the same 24 questions.",
                "",
                "| Model | Instructions | Example | BF16 GGUF | Q4 | Kept | Lost | Gained |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *formats,
                "",
            ]
            if formats
            else []
        ),
        *robustness(data),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=MODELS)
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        if args.key != "teacher":
            raise ValueError("Expected a teacher")
        from teach_large import LargeTeacher

        live = LargeTeacher(context=1536, memory_fraction=0.695)
        if not trial.file("teacher").is_file():
            trial.run("teacher", engine=live)
        serve_engine(live)
    else:
        run(args.key)
