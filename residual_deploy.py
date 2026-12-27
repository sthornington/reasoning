"""Score standard GGUF exports with and without fixed-budget channel corrections."""

import argparse

import ffn_residual as res
import trace_deploy as trace

ROLES = {"repair-" + k: k for k in res.ARMS}


def config(arm):
    base = trace.config("source")
    info = trace.pr.export_info(res.SOURCE, res.fmt(arm))
    if info["base"] != base["model"] or info["source"] != base["weights"]["source"]:
        raise ValueError("Different correction parent")
    return {**base, "model": info["sha256"], "weights": info}


def jobs():
    import live_reserve as live
    from campaign import Work

    yield Work(
        "repair-build",
        res.DONE,
        ("./run-ffn-residual",),
        (res.PARENT.with_suffix(".json"), res.LINEAGE, res.GRAMS / "complete.json"),
    )
    for key, arm in ROLES.items():
        yield Work(
            "repair-direct-" + arm,
            trace.tool.done(key),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "residual_deploy.py",
                arm,
            ),
            (res.DONE, trace.pr.TOKENS, trace.tool.done(trace.tag("source"))),
        )
    yield from live.trials((key, "reserve") for key in ROLES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=res.ARMS)
    arm = parser.parse_args().arm
    trace.trial.deploy("repair-" + arm, config(arm), res.SOURCE, res.fmt(arm))
