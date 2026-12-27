"""Deploy the paired next-token corrections at fixed Q4 size."""

import argparse
import fcntl

import prefix_fit as fit
import trace_deploy as trace
from binding_portable import weights
from matched_width import FMT


def key(arm):
    return fit.name(arm) + "-check"


def baseline():
    return trace.config(fit.study.drift.BASE)


def config(arm):
    original = baseline()
    info = trace.pr.export_info(fit.name(arm), FMT)
    if info["source"] != fit.verified(arm) or any(
        info[k] != original["weights"][k] for k in ("parameters", "bytes")
    ):
        raise ValueError("Not a matching Q4 deployment")
    return {**original, "model": info["sha256"], "weights": info}


def prepare(arm):
    expected = fit.verified(arm)
    with (fit.folder(arm) / "convert.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _, meta = weights(fit.name(arm), FMT)
        if meta["source"] != expected or meta != config(arm)["weights"]:
            raise ValueError("Q4 export changed")


def jobs(arms=fit.ARMS):
    import live_reserve as live
    from campaign import Work

    for arm in arms:
        output = fit.folder(arm) / "portable" / (FMT + ".json")
        yield Work(
            "prefix-export-" + arm,
            output,
            ("python3", "-u", "prefix_deploy.py", arm, "export"),
            (fit.DONE,),
        )
        yield Work(
            "prefix-direct-" + arm,
            trace.tool.done(key(arm)),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "prefix_deploy.py",
                arm,
                "direct",
            ),
            (output, trace.pr.TOKENS, trace.tool.done(trace.tag(fit.study.drift.BASE))),
        )
        yield from live.trials([("prefix-" + arm, "reserve")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=fit.ARMS)
    p.add_argument("action", choices=["export", "direct"])
    a = p.parse_args()
    if a.action == "export":
        prepare(a.arm)
    else:
        trace.trial.deploy(key(a.arm), config(a.arm), fit.name(a.arm), FMT)
