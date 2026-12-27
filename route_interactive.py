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
PORTABLE = {"base-q4": "base", "fit-q4": trial.FIT}
MODELS = {
    **trial.MODELS,
    **{tag: trial.MODELS[source] + " Q4" for tag, source in PORTABLE.items()},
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
    ref = read(OUT / "teacher/independent.json")
    ids = [r["uid"] for r in ref["rows"]]
    if (
        len(ids) != 24
        or len(set(ids)) != 24
        or cfg != setup(key)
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
    f = LAB / model(PORTABLE[key]) / "portable" / (suffix.FMT + ".gguf")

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
    cmd = (
        ["./vllm-run", "memory_watch.py", "route_interactive.py", "teacher", "--worker"]
        if key == "teacher"
        else ["./torch-run", "policy_public.py", model(key), "--worker"]
    )
    if key in PORTABLE:
        standalone(key, config)
    else:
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


def report():
    rows = []
    exports = []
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
        "In this [interactive replay](ACTIVATIONS.md#can-clearer-instructions-restore-autonomous-evidence-use), the student must request the two sources itself. Both counts tasks with both correct records. Correct requires the decision and both citations. Supplied bypasses retrieval. Pairs requires both comparisons correct on an exhibit. There are 24 decisions and 12 pairs. This uses the same development cases that motivated the test.",
        "",
        "Plain omits the example of the final answer. Gained and Lost compare with the same model under Original with the example. Kept, Missed and Pairs kept compare with the direct teacher using identical instructions. A dash indicates that the matching reference is pending.",
        "",
        "| Model | Instructions | Example | Both | Correct | Pairs | Supplied | Gained | Lost | Kept | Missed | Pairs kept |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *(
            [
                "Compare the same sources before and after deployment to 1.55 GB Q4_K_M files. Each column counts independent decisions out of 24. The change also includes the runtime.",
                "",
                "| Model | Instructions | Example | Native | Q4 | Kept | Lost | Gained |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *exports,
                "",
            ]
            if exports
            else []
        ),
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
