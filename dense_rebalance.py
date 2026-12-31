"""Compare paired width trades on fixed prompts, then check untouched histories."""

import math
import subprocess
import sys
import time
from pathlib import Path
from statistics import fmean

import dense_rebalance_native as native
import dense_rebalance_plan as plan
from binding_portable import checksum
from skills_probe import digest
from width_study import read

base, c, e = native.base, native.c, native.e
FIT, CHECK = "fit", "check"
SCRIPT = "dense_rebalance.py"


def marker(budget, stage):
    if budget not in plan.BUDGETS or stage not in (FIT, CHECK):
        raise ValueError("Wrong budget or panel")
    return native.ROOT / str(budget) / (stage + ".json")


def masks(budget, stage):
    profiles = plan.profiles()
    if stage == FIT:
        candidates = [
            plan.widths(budget, x, s) for x in plan.draw(budget) for s in (1, -1)
        ]
        candidates.extend((candidates[0], candidates[1], [budget] * 26))
    else:
        selected = checked(budget, FIT)["plan"]["widths"]
        candidates = [selected[k] for k in plan.ARMS]
        candidates.extend(candidates[:2])

    def bits(widths):
        doc = plan.physical(budget, widths, profiles)
        return [(1 << 33) - 1 - sum(1 << v for v in ids) for ids in doc["keep"]]

    return [[0] * 26, *map(bits, candidates), [0] * 26]


def setup(budget, stage):
    marker(budget, stage)
    xs = plan.prompts(stage == CHECK)
    bits = masks(budget, stage)
    return (
        {
            "script": checksum(Path(__file__)),
            "selection": checksum(Path(plan.__file__)),
            "build": native.built(),
            "budget": budget,
            "phase": stage,
            "parent": base.pack.s.files(base.pack.s.WIDE)[1],
            "trajectories": read(plan.turns.READY)["digest"],
            "local": read(plan.a.DONE)["digest"],
            "fit": read(marker(budget, FIT))["digest"] if stage == CHECK else None,
            "masks": digest(bits),
            "prompts": digest(xs),
        },
        xs,
        bits,
    )


def summarize(obs):
    first, *rest = obs
    n = len(first)
    if n not in (48, 96):
        raise ValueError("Wrong history count")
    out = []
    for seq in rest:
        out.append(
            {
                "kl": fmean(v for _, v in seq),
                "same": sum(x[0] == y[0] for x, y in zip(first, seq, strict=True)),
            }
        )
    return out


def validate(stage, obs, n, m):
    if (
        len(obs) != m
        or any(len(row) != n for row in obs)
        or any(
            type(t) is not int or not 0 <= t < 131072 or not 0 <= z < math.inf
            for row in obs
            for t, z in row
        )
    ):
        raise ValueError("Wrong measurements")
    if (
        any(v for _, v in obs[0])
        or obs[0] != obs[-1]
        or obs[1:3] != (obs[-4:-2] if stage == FIT else obs[-3:-1])
    ):
        raise ValueError("Control or replay failed")


def analyze(budget, stage, obs):
    stats = summarize(obs)
    if stage == FIT:
        return plan.estimates(budget, [v["kl"] for v in stats[: 2 * plan.N]])
    return {k: stats[i] for i, k in enumerate(plan.ARMS)}


def checked(budget, stage, path=None):
    cfg, xs, bits = setup(budget, stage)
    data = c.load(path or marker(budget, stage), cfg)
    obs = data["observations"]
    validate(stage, obs, len(xs), len(bits))
    if data["plan"] != analyze(budget, stage, obs) or not 0 < data["seconds"] < 1e5:
        raise ValueError("Mask or score changed")
    return data


def parse(text):
    lines = text.splitlines()
    if not lines or lines[-1] != "VERIFIED":
        raise ValueError("Missing final readback")
    records = []
    for i, line in enumerate(lines[:-1]):
        a, b, *row = line.split()
        if a != "RESULT" or int(b) != i:
            raise ValueError("Wrong record")
        records.append(
            [[int(t), float(v)] for t, v in zip(row[::2], row[1::2], strict=True)]
        )
    return records


def run(budget, stage):
    dst = marker(budget, stage)
    if dst.exists():
        return checked(budget, stage)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cfg, xs, bits = setup(budget, stage)
    files = base.pack.s.verify(base.pack.s.WIDE)

    def line(v):
        return " ".join(map(str, v)) + "\n"

    payload = (
        line([len(xs)])
        + "".join(line([len(x), *x]) for x in xs)
        + line([len(bits)])
        + "".join(map(line, bits))
    )
    log = dst.with_suffix(".log")
    start = time.perf_counter()
    with log.open("w") as err:
        response = subprocess.run(
            [native.EXE, *files],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            check=True,
            env=e.m.p.env(),
        )
    elapsed = time.perf_counter() - start
    if "offloaded 27/27 layers to GPU" not in log.read_text(
        errors="replace"
    ) or files != base.pack.s.verify(base.pack.s.WIDE):
        raise ValueError("Different device or parent")
    obs = parse(response.stdout)
    validate(stage, obs, len(xs), len(bits))
    summary = analyze(budget, stage, obs)
    c.save(
        dst,
        cfg,
        {"seconds": elapsed, "observations": obs, "plan": summary},
        lambda f: checked(budget, stage, f),
    )
    print(
        "Verified entire model", budget, stage, len(obs), round(elapsed, 2), flush=True
    )


def jobs():
    from campaign import Work

    yield native.job()
    for budget in plan.BUDGETS:
        for stage in (FIT, CHECK):
            needs = (native.BUILD, plan.turns.READY, plan.a.DONE)
            if stage == CHECK:
                needs += (marker(budget, FIT),)
            yield Work(
                f"rebalance-{stage}-{budget}",
                marker(budget, stage),
                (*base.t.d.CMD[:-1], SCRIPT, str(budget), stage),
                needs,
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(int(sys.argv[1]), sys.argv[2])
