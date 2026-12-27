"""Independent comparisons of full-width route transplants and their Q4 files."""

import argparse

import portable_reasoning as pr
import precision_trial as trial
import route_interactive as study
import route_parent as parent
from binding_portable import weights
from campaign import Work
from policy_public import job as public
from route_suffix import FMT
from skills_probe import LAB


def tag(arm):
    return parent.name(arm) + "-q4"


def cfg(arm):
    model = parent.name(arm)
    info = pr.export_info(model, FMT)
    if info["source"] != parent.verify(arm)["model"]:
        raise ValueError("Wrong full-width parent")
    return {
        **study.setup("fit-q4"),
        "model": info["sha256"],
        "weights": info,
        "routes": trial.protocol(trial.FINAL),
        "guard": pr.PINNED,
    }


def jobs():
    for arm in parent.ARMS:
        model = parent.name(arm)
        yield Work(
            "parent-check-" + arm,
            parent.done(arm),
            ("./torch-run", "route_parent.py", arm),
            (LAB / model / "transfer.json", pr.ROOT / "student/complete.json"),
        )
        yield public(model)
        yield Work(
            "parent-q4-" + arm,
            study.done(tag(arm)),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "parent_deploy.py",
                arm,
                "direct",
            ),
            (
                LAB / model / "portable" / (FMT + ".json"),
                parent.done(arm),
                study.done("fit-q4"),
                pr.TOKENS,
            ),
        )
    for arm in parent.ARMS:
        folder = pr.destination(parent.name(arm), FMT, False)
        yield Work(
            "parent-long-" + arm,
            folder / "deliberating-complete.json",
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "parent_deploy.py",
                arm,
                "deliberating",
            ),
            (study.done(tag(arm)),),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=parent.ARMS)
    p.add_argument("mode", choices=["convert", "direct", "deliberating"])
    args = p.parse_args()
    model = parent.name(args.arm)
    if args.mode == "convert":
        parent.verify(args.arm)
        weights(model, FMT)
    elif args.mode == "direct":
        trial.deploy(tag(args.arm), cfg(args.arm), model, FMT)
    else:
        cfg(args.arm)
        pr.run(model, FMT, "deliberating")
