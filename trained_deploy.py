"""Verify deployed sorted weights learned before compression."""

import argparse

import route_revision as revision
import trained_order as t
from selective_deploy import trace


def config(key):
    info = t.checked(t.KEYS[key])
    base = t.d.config(*t.d.ROLES[t.PARENT])
    if info["base"] != base["model"]:
        raise ValueError("Different trained parent")
    return {**base, "model": info["sha256"], "weights": info}


def jobs():
    import live_reserve as live
    from campaign import Work

    yield Work(
        "trained-build",
        t.DONE,
        ("./run-trained-order",),
        (t.f.DONE, trace.tool.done(t.PARENT)),
    )
    for key in t.KEYS:
        cmd = (
            "flock",
            ".local/gpu.lock",
            ".local/research-tools/bin/python",
            "-u",
            "memory_watch.py",
        )
        for mode in revision.r.MODES:
            baseline = revision.marker(t.PARENT, mode)
            yield Work(
                key + "-revision-" + mode,
                revision.marker(key, mode),
                (*cmd, "route_revision.py", key, mode),
                (t.DONE, revision.INPUTS, baseline),
            )
        yield Work(
            key + "-direct",
            trace.tool.done(key),
            (*cmd, "trained_deploy.py", key),
            (t.DONE, trace.tool.done(t.PARENT), revision.marker(key, "direct")),
        )
    yield from live.trials((k, "reserve") for k in t.KEYS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=t.KEYS)
    arg = parser.parse_args()
    trace.trial.deploy(arg.key, config(arg.key), t.SOURCE, arg.key)
