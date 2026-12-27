"""Evaluate the merged and reloaded edits in a standalone, unchanged Q4 budget."""

import argparse
import fcntl
import os

import selective_edit as edit
import trace_deploy as trace
from binding_portable import weights
from matched_width import FMT
from skills_probe import LAB

ROLES = {f"selective-{r}-{a}": (r, a) for r in edit.s.SOURCES for a in edit.ARMS}
REFERENCES = {"narrow": "unrelated_5120", "core": "source"}
BASELINES = {"narrow": "narrow-unrelated_5120", "core": "core"}


def output(role, arm):
    return LAB / edit.name(role, arm) / "portable" / (FMT + ".json")


def config(role, arm):
    saved = edit.verified(role)["results"][arm]
    base = trace.config(REFERENCES[role])
    info = trace.pr.export_info(edit.name(role, arm), FMT)
    if info["source"] != saved["model"] or any(
        info[k] != base["weights"][k] for k in ("parameters", "bytes")
    ):
        raise ValueError("Not a fixed-size native edit")
    return {**base, "model": info["sha256"], "weights": info}


def prepare(role, arm):
    name = edit.name(role, arm)
    expected = edit.verified(role)["results"][arm]["model"]
    with (LAB / name / "convert.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _, meta = weights(name, FMT)
        if meta["source"] != expected or meta != config(role, arm)["weights"]:
            raise ValueError("Different Q4 export")
    print("Verified", name, meta["bytes"], flush=True)


def jobs():
    import live_reserve as live
    from campaign import Work

    for key, (role, arm) in ROLES.items():
        body = ("selective_deploy.py", key)
        yield Work(
            key + "-export",
            output(role, arm),
            ("python3", "-u", *body, "export"),
            (edit.marker(role),),
        )
        yield Work(
            key + "-direct",
            trace.tool.done(key),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                *body,
                "direct",
            ),
            (
                edit.marker(role),
                output(role, arm),
                trace.pr.TOKENS,
                trace.tool.done(trace.tag(REFERENCES[role])),
            ),
        )
    yield from live.trials((k, "reserve") for k in ROLES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=(*ROLES, *edit.s.SOURCES))
    parser.add_argument("mode", choices=("direct", "export", "batch"))
    arg = parser.parse_args()
    if arg.mode == "batch":
        if (
            os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or arg.key not in edit.s.SOURCES
        ):
            raise ValueError("Requires CPU-only batch conversion")
        for variant in edit.ARMS:
            prepare(arg.key, variant)
    else:
        source, variant = ROLES[arg.key]
        if arg.mode == "export":
            prepare(source, variant)
        else:
            trace.trial.deploy(
                arg.key, config(source, variant), edit.name(source, variant), FMT
            )
