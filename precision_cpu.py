"""Single-user CPU control for the compact interactive prompt, run without GPU access."""

import asyncio
import os

import precision_patch as patch
import route_interactive as study
from binding_portable import BINS, checksum
from evaluate_gguf import check_template
from followups import row, wins
from inquiry import write
from mac_core import server
from research_trial import OUT, assess
from route_tools import THREADS, Serial
from skills_probe import digest
from width_study import read

CONDITION = "Compact-example"
BASE = OUT / "cpu-precision"
ARMS = ("q4", *patch.ARMS)


def config(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected CPU trial")
    cfg = study.setup("fit-q4")
    info = cfg["weights"] if arm == "q4" else patch.checked(arm)
    return {
        **cfg,
        "weights": info,
        "model": info["sha256"],
        "slots": 1,
        "threads": THREADS,
        "prompt": CONDITION,
    }


def validated(arm):
    return checked_logs(BASE / arm, config(arm))


def checked_logs(folder, cfg):
    if read(folder / "plan.json") != cfg:
        raise ValueError("Changed single-slot replay")
    reference = study.verify("fit-q4", study.setup("fit-q4"))[CONDITION]
    run = {}
    for mode in study.MODES:
        d = read(folder / (mode + ".json"))
        ref = reference[mode]
        if (
            d["digest"] != ref["digest"]
            or d.get("limit", 24) != 24
            or [x["uid"] for x in d["rows"]] != [x["uid"] for x in ref["rows"]]
            or any(
                any(type(r[k]) is not bool for k in ("facts", "web", "correct", "done"))
                or (r["correct"] and not (r["done"] and r["facts"] and r["web"]))
                for r in d["rows"]
            )
        ):
            raise ValueError("Single-slot replay mismatch")
        run[mode] = d
    return run


async def run():
    from mcp_client import connect

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU only")
    for arm in ARMS:
        cfg = config(arm)
        root = BASE / arm
        f = root / "plan.json"
        done = root / "complete.json"
        if f.exists() and read(f) != cfg:
            raise RuntimeError("Changed CPU plan")
        if done.exists():
            verify(arm)
            continue
        print("Start", arm, flush=True)
        write(f, cfg)
        model = patch.BASE / (patch.FMT + ".gguf") if arm == "q4" else patch.file(arm)
        if checksum(model) != cfg["model"]:
            raise ValueError("Wrong file")
        with (
            (root / "cpu.log").open("w") as log,
            server(
                model, str(BINS / "llama-server"), slots=1, cpu_threads=THREADS, log=log
            ) as engine,
        ):
            check_template(engine)
            async with connect() as call:
                await assess(
                    Serial(engine),
                    call,
                    root.relative_to(OUT),
                    snapshot=cfg["snapshot"],
                    instructions=study.instructions()[CONDITION],
                    include_staged=False,
                )
        if checksum(model) != cfg["model"]:
            raise ValueError("Changed file")
        write(done, {"spec": cfg, "digest": digest(validated(arm))})
        print(arm, len(wins(verify(arm)["independent"]["rows"])), flush=True)


def verify(arm):
    data = validated(arm)
    if read(BASE / arm / "complete.json") != {
        "spec": config(arm),
        "digest": digest(data),
    }:
        raise ValueError("Changed CPU result")
    return data


def report():
    import precision_trial as trial

    rows = []
    overlap = []
    cpu, gpu = {}, {}
    for arm in ARMS:
        if (BASE / arm / "complete.json").is_file():
            runs = verify(arm)
            r = runs["independent"]["rows"]
            cpu[arm] = wins(r)
            if arm == "q4":
                gpu[arm] = wins(
                    study.verify("fit-q4", study.setup("fit-q4"))[CONDITION][
                        "independent"
                    ]["rows"]
                )
            elif trial.done(arm).exists() and "q4" in cpu:
                data = trial.results(arm, trial.config(arm))
                if digest(data) != read(trial.done(arm))["digest"]:
                    raise ValueError("Changed comparison")
                gpu[arm] = wins(data[0][CONDITION]["independent"]["rows"])
                x, y = gpu[arm] - gpu["q4"], cpu[arm] - cpu["q4"]
                overlap.append(
                    row(
                        patch.ARMS[arm][0],
                        len(gpu[arm] & cpu[arm]),
                        len(x),
                        len(y),
                        len(x & y),
                        len(gpu["q4"] - gpu[arm]),
                        len(cpu["q4"] - cpu[arm]),
                    )
                )
            rows.append(
                row(
                    "Q4 reference" if arm == "q4" else patch.ARMS[arm][0],
                    sum(s["facts"] and s["web"] for s in r),
                    len(wins(r)),
                    len(wins(r, paired=True)),
                    len(wins(runs["supplied"]["rows"])),
                )
            )
    if not rows:
        return []
    return [
        "### Do the same files retrieve records on the CPU?",
        "",
        "Run one request at a time on four GB10 CPU threads with the GPU disabled for this worker. Keep the shorter instructions and example. A separate training or evaluation job can share memory bandwidth. This tests correctness on the local ARM CPU. Mac performance remains unmeasured.",
        "",
        "| BF16 tensors | Both records /24 | Independent /24 | Both comparisons /12 | Supplied /24 |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
        *(
            [
                "Compare exact decisions across runs. Each gain or loss uses the Q4 reference on that device. Shared gains require both devices to recover the same previously missed decision. CPU and GPU differ in batching as well as backend.",
                "",
                "| BF16 tensors | Both correct | GPU gains | CPU gains | Shared gains | GPU losses | CPU losses |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *overlap,
                "",
            ]
            if overlap
            else []
        ),
    ]


if __name__ == "__main__":
    asyncio.run(run())
