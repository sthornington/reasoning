"""Run the frozen MCP benchmark with an offline student, preserving the teacher snapshot."""

import argparse
import asyncio
import subprocess

from evidence_policy import ROOT
from host_snapshot import fingerprint
from inquiry import write
from policy_geometry import ARMS as GEOMETRY_ARMS
from policy_geometry import name as adjusted
from policy_train import student, trained
from research_trial import OUT, Remote, serve_engine, trial
from route_transfer import load_checked
from skills_probe import LAB
from width_study import SEEDS, read

MODES = ("independent", "supplied", "staged")


def attention(seed):
    from binding import export, source

    return (source(seed), export(seed, "guard"), export(seed, "paired"))


def marker(model):
    if model.startswith("interchange_"):
        from interchange import BASE

        return BASE / model / "complete.json"
    if model.startswith("stepfit_"):
        from relay_study import ROOT as directory

        return directory / model / "depth-fit-check.json"
    if model.startswith(("relay_", "restore_", "closing_", "fullwidth_")):
        from relay_study import ROOT as directory
    elif model.startswith("buttons_"):
        from switch_study import ROOT as directory
    elif model.startswith("arg_"):
        from argument_study import ROOT as directory
    elif model.startswith("lookup_"):
        from dispatch_study import ROOT as directory
    elif any(model in attention(seed) for seed in SEEDS):
        from binding import ROOT as directory
    else:
        directory = ROOT
    return directory / model / "complete.json"


def models(seed):
    from argument_study import ARMS, model
    from closing_edit import candidates as closing
    from compact_transfer import models as compact
    from condition_study import candidates
    from context_fit import candidates as context
    from depth_fit import candidates as steps
    from dispatch_study import models as lookups
    from interchange_fit import candidates as interchanges
    from relay_study import ARMS as RELAYS
    from relay_study import edited as relay
    from route_parent import candidates as fullwidth
    from route_restore import candidates as restored
    from switch_study import ARMS as BUTTONS
    from switch_study import edited as buttons

    return (
        student(seed),
        *steps(seed),
        *restored(seed),
        *closing(seed),
        *context(seed),
        *interchanges(seed),
        *fullwidth(seed),
        *attention(seed),
        *candidates(seed),
        *compact(seed),
        *(name for name, _ in lookups(seed)),
        *(model(seed, arm) for arm in ARMS),
        *(buttons(seed, arm) for arm in BUTTONS),
        *(relay(seed, arm) for arm in RELAYS),
        trained(seed, "soft"),
        trained(seed, "keys"),
        trained(seed, "shuffled"),
        trained(seed, "hard"),
        *(adjusted(seed, arm) for arm in GEOMETRY_ARMS),
    )


def label(model):
    return "directory_" + model


def verify(model):
    current = read(LAB / model / "export.json")["digest"]
    if current != read(marker(model))["model"]:
        raise ValueError("Different checkpoint")
    return current


def worker(model):
    engine, identity = load_checked(model)
    if identity != verify(model):
        raise RuntimeError("Wrong model")
    serve_engine(engine)
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Engine altered weights")


def run(model):
    identity = verify(model)
    folder = OUT / label(model)
    config = {
        "model": identity,
        "snapshots": {
            mode: read(OUT / "teacher" / f"{mode}.json")["digest"] for mode in MODES
        },
    }
    path = folder / "protocol.json"
    if path.exists() and read(path) != config:
        raise RuntimeError("Snapshot changed")
    write(path, config)
    with subprocess.Popen(
        ["./torch-run", "policy_public.py", model, "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        remote = Remote(process)
        if remote.receive() != "READY":
            raise RuntimeError("Model unavailable")
        try:
            asyncio.run(trial(remote, label(model)))
        finally:
            remote.send("END")
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError("Model exited before verifying rollback")
    for mode in MODES:
        reference = read(OUT / "teacher" / f"{mode}.json")
        data = read(folder / f"{mode}.json")
        if data["digest"] != reference["digest"] or [
            r["uid"] for r in data["rows"]
        ] != [r["uid"] for r in reference["rows"]]:
            raise ValueError("Different evidence or questions")
    write(folder / "complete.json", config)


def job(model):
    from campaign import Work

    return Work(
        f"mcp-{model}",
        OUT / label(model) / "complete.json",
        (".local/research-tools/bin/python", "-u", "policy_public.py", model),
        (
            marker(model),
            *(OUT / "teacher" / f"{mode}.json" for mode in MODES),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=[m for seed in SEEDS for m in models(seed)])
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    (worker if args.worker else run)(args.model)
