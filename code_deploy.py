"""Check reloaded three-bit changes on independent decisions, tool calls and games."""

import argparse

import code_fit as c
import matched_positions as m
import trained_deploy as baseline
from inquiry import write

SORTED = "distilled-energy"
trace = baseline.trace


def config(k):
    base = baseline.config(SORTED)
    info = c.checked(c.KEYS[k])
    if info["sorted"] != base["model"] or any(
        info[f] != base["weights"][f] for f in ("bytes", "parameters", "base")
    ):
        raise ValueError("Not a matched edit")
    return {**base, "model": info["sha256"], "weights": info}


def jobs():
    import live_reserve as live
    from campaign import Work

    for key in c.KEYS:
        cmd = (
            "flock",
            ".local/gpu.lock",
            ".local/research-tools/bin/python",
            "-u",
            "memory_watch.py",
            "code_deploy.py",
            key,
        )
        yield Work(
            key + "-matched",
            m.marker(key),
            (*cmd, "matched"),
            (c.DONE, m.INPUTS, m.marker(SORTED)),
        )
        yield Work(
            key + "-direct",
            trace.tool.done(key),
            (*cmd, "direct"),
            (c.DONE, m.marker(key), trace.tool.done(SORTED)),
        )
    yield from live.trials((key, "reserve") for key in c.KEYS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=c.KEYS)
    p.add_argument("mode", choices=("direct", "matched"))
    args = p.parse_args()
    k = args.key
    cfg = config(k)
    if args.mode == "direct":
        trace.trial.deploy(k, cfg, c.trained.SOURCE, k)
    else:
        fp, rows = m.v.run_student(
            k, "direct", m.tokens()["data"], m.prompts(), m.BASE, m.SPLIT
        )
        if fp != cfg["model"]:
            raise ValueError("Different exported weights")
        write(m.marker(k), m.record(k, fp, rows))
        m.checked(k)
