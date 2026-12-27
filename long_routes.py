"""Replay the 288 route decisions at the teacher's 768-token limit on the same Q4 files."""

import argparse

import contrast_width
import portable_reasoning as pr
import trace_deploy as study
from binding_portable import BINS, buffers, checksum
from cognition import DIRECT
from followups import row
from infer import path_for
from inquiry import write
from mac_core import server
from matched_width import FMT
from relay_study import ROOT, check, collect, panel, path, protocol
from route_suffix import FINAL
from skills_probe import LAB, digest
from width_study import read

INPUTS = ROOT / "route-long-inputs.json"
PINNED = "5e14c121bc2a8d71e09245362d8c68f499901ed5f433959052887fcd9a4afb76"
MODE = "deliberating"
ARMS = ("source", *contrast_width.STUDIES, study.drift.BASE, *study.CORRECTIONS)


def prompts():
    return [(DIRECT, q.prompt) for q in panel(FINAL)]


def prepare():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        LAB / study.MODELS["source"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    pr.verified_inputs(tok)
    ps = prompts()
    ids = pr.tokenize(tok, ps)[MODE]
    if digest((ps, ids)) != PINNED:
        raise ValueError("Different long route inputs")
    write(INPUTS, ids)


def done(arm):
    return ROOT / study.tag(arm) / "long-complete.json"


def spec(arm):
    weights = study.config(arm)["weights"]
    return {
        "weights": weights,
        "inputs": PINNED,
        "panel": protocol(FINAL),
        "slots": pr.BATCH,
        "context": pr.CONTEXT,
        "budget": pr.MODES[MODE],
    }


def attempts(key, fp, mode):
    rows = check(read(path(key, FINAL, mode)), fp, FINAL, mode)
    return (
        study.trial.count_routes(rows),
        sum(not r["done"] for r in rows),
        digest(rows),
    )


def run(arm):
    setup = spec(arm)
    ps = prompts()
    ids = read(INPUTS)
    if digest((ps, ids)) != PINNED:
        raise ValueError("Changed route tokenization")
    file = LAB / study.MODELS[arm] / "portable" / (FMT + ".gguf")
    fp = setup["weights"]["sha256"]
    if checksum(file) != fp:
        raise ValueError("Changed Q4 weights")
    logfile = done(arm).with_suffix(".log")
    with (
        logfile.open("w") as log,
        server(
            file,
            str(BINS / "llama-server"),
            slots=pr.BATCH,
            log=log,
            show_buffers=True,
            context_per_slot=pr.CONTEXT,
        ) as client,
    ):
        pr.check_template(client)
        engine = pr.Portable(client, pr.BATCH, MODE)
        engine.thinking = True
        engine.ids = dict(zip(ps, ids, strict=True))
        collect(engine, study.tag(arm), fp, FINAL, MODE)
    use = buffers(logfile.read_text(errors="replace"))
    if checksum(file) != fp or set(use) != {"KV", "model", "compute"}:
        raise ValueError("Invalid deployment")
    right, cut, record = attempts(study.tag(arm), fp, MODE)
    write(
        done(arm),
        {
            "spec": setup,
            "digest": record,
            "buffers": use,
            "seconds": sum(c[-1] for c in engine.calls)
            if sum(c[0] for c in engine.calls) == len(ps)
            else None,
        },
    )
    print(arm, len(right), cut, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "route-long-inputs",
        INPUTS,
        ("./torch-run", "long_routes.py", "inputs"),
        (pr.TOKENS,),
    )
    for arm in ARMS:
        yield Work(
            "route-long-" + arm,
            done(arm),
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "long_routes.py",
                arm,
            ),
            (INPUTS, study.tool.done(study.tag(arm)), path("teacher", FINAL, MODE)),
        )


def report():
    if not done("source").exists():
        return []
    teacher = attempts("teacher", path_for("teacher").name, MODE)[0]
    rows = []
    parent = None
    for arm in ARMS:
        if not done(arm).exists():
            continue
        fp = spec(arm)["weights"]["sha256"]
        result = read(done(arm))
        after, cut, record = attempts(study.tag(arm), fp, MODE)
        if result["spec"] != spec(arm) or result["digest"] != record:
            raise ValueError("Different long test")
        short = attempts(study.tag(arm), fp, "direct")[0]
        if arm == "source":
            parent = after
        rows.append(
            row(
                study.title(arm),
                len(short),
                len(after),
                len(short - after),
                len(after - short),
                cut,
                len(parent & after),
                len(parent - after),
                len(after - parent),
                len(teacher - after),
                round(result["seconds"], 1) if result["seconds"] is not None else "–",
            )
        )
    return [
        "### Do the same route losses persist with deliberation?",
        "",
        f"All files face the same 288 routes. The 120B teacher solved {len(teacher)} with a 768-token limit. Short uses 24 tokens in direct mode. Long allows 768 with the native reasoning instructions. The change in prompt and budget prevents attributing differences to time alone. The first Lost and Gained columns compare modes in each file. Kept, Lost and New compare each long run with the 3.22B source in long mode. Seconds cover long generation calls at 12 slots. A dash means a resumed run lacks full timing.",
        "",
        "| File | Short | Long | Lost | Gained | Long cuts | Kept | Lost | New | Teacher wins missed | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("inputs", *ARMS))
    a = p.parse_args()
    if a.arm == "inputs":
        prepare()
    else:
        run(a.arm)
