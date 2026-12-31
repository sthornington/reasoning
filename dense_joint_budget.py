"""Protect the full residual stream and final block at the cost of narrowed Joint."""

import math
from pathlib import Path

import dense_budget_pack as b
import dense_joint_bridge as j
import dense_rebalance as r
from binding_portable import checksum
from width_study import read

a, c = b.alloc, b.c
SCRIPT = Path(__file__)
ROOT = j.ROOT / "budget"
DONE = ROOT / "exports.json"
FIT = r.marker(23, r.FIT)
EVEN, GUIDED, REVERSE = WIDTHS = ("even", "guided", "reverse")
BASE = j.JOINT


def key(w, m):
    if w not in WIDTHS or m != BASE:
        raise ValueError("Unknown layout")
    return w + "-" + m


def files(w, m):
    s = key(w, m)
    return ROOT / (s + ".gguf"), ROOT / (s + ".lora.gguf")


def config():
    return {
        "program": checksum(SCRIPT),
        "base": read(j.DONE)["digest"],
        "coefficients": read(FIT)["digest"],
        "local": read(a.g.DONE)["digest"],
        "inputs": [checksum(Path(x.__file__)) for x in (a, r, r.plan, b, b.p, j)],
    }


def counts(w, benefit):
    key(w, BASE)
    if len(benefit) != 26 or not all(map(math.isfinite, benefit)):
        raise ValueError("Unknown ranking")
    nums = [28] * 25 + [33]
    for part in a.PARTS:
        ranked = sorted((k for k in part if k != 25), key=lambda i: (-benefit[i], i))
        for z in range(len(ranked) // 2):
            delta = {EVEN: 0, GUIDED: 3, REVERSE: -3}[w]
            nums[ranked[z]] += delta
            nums[ranked[-1 - z]] -= delta
    if [sum(33 - nums[i] for i in part) for part in a.PARTS] != [75, 50]:
        raise ValueError("Unbalanced costs")
    return nums


def designs():
    benefit = r.checked(23, r.FIT)["plan"]["benefit"]
    profiles = r.plan.profiles()
    held = [a.metrics(i, True) for i in range(26)]
    plans = {}
    for w in WIDTHS:
        sizes = counts(w, benefit)
        keep = [profiles[i][sizes[i]][2] for i in range(25)] + [list(range(33))]
        plans[w] = {
            "keep": keep,
            "shape": {"widths": [256 * k for k in sizes]},
            "diagnostic": a.summarize(keep, held),
        }
    return plans


def restrict(data, keep):
    import numpy as np

    if (
        len(keep) != 26
        or keep[-1] != list(range(33))
        or any(
            not group
            or sorted(set(group)) != group
            or min(group) < 0
            or max(group) >= 33
            for group in keep
        )
    ):
        raise ValueError("Invalid channel selection")
    result = {}
    for i in a.ADAPTED:
        rank = 32 if i == 25 else 4
        left, right = (f"blk.{i}.ffn_down.weight.lora_{k}" for k in ("a", "b"))
        x, y = data[left], data[right]
        if x.shape != (rank, 8448) or y.shape != (3072, rank):
            raise ValueError("Unknown rank")
        new = x.reshape(rank, 33, 256)[:, keep[i], :].reshape(rank, -1)
        if not np.array_equal(new, x[:, a.g.m.columns(keep[i])]):
            raise ValueError("Adapter selection mismatch")
        result[left] = np.ascontiguousarray(new)
        result[right] = y
    if data.keys() != result.keys():
        raise ValueError("Unknown sites")
    return {k: result[k] for k in data}


def checked(file=DONE, verify=False):
    out = c.load(file, config())
    wide = j.checked()
    orig = wide[j.key(j.WIDE, BASE)]
    drift = wide[j.key(j.NARROW, BASE)]
    if out["plans"] != designs() or set(out["files"]) != set(WIDTHS):
        raise ValueError("Changed selection")
    rows = list(out["files"].values())
    if len({z["bytes"] for z in rows}) != 1 or len({z["model"] for z in rows}) != 3:
        raise ValueError("Unmatched or identical exports")
    for w, rec in out["files"].items():
        paths = files(w, BASE)
        if (
            rec["parameters"]
            != orig["parameters"] - 125 * 256 * 3072 * 3 - 75 * 256 * 4
            or rec["bytes"] != sum(f.stat().st_size for f in paths)
            or rec["bytes"] - (orig["bytes"] - 125 * 110 * 3072 * 3 - 75 * 256 * 8)
            not in (96, 128)
            or abs(rec["bytes"] / drift["bytes"] - 1) > 0.001
            or (
                verify
                and [checksum(x) for x in paths] != [rec["model"], rec["adapter"]]
            )
        ):
            raise ValueError("Deployment mismatch")
    return out


def run():
    import bit_tensors

    if DONE.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, plans = config(), designs()
    m, f = j.files(j.WIDE, BASE)
    source = j.checked()[j.key(j.WIDE, BASE)]
    if checksum(m) != source["model"] or checksum(f) != source["adapter"]:
        raise ValueError("Changed source")
    if source["model"] != b.s.files(b.s.WIDE)[1]["model"]:
        raise ValueError("Different fitting base")
    gg = bit_tensors.library()
    weights, base = j.load(gg, f), gg.GGUFReader(str(m))
    records = {}
    for w, plan in plans.items():
        model, adapter = files(w, BASE)
        factors = restrict(weights, plan["keep"])
        sha, params, _ = b.write(gg, base, plan, model, False)
        j.save_adapter(gg, adapter, factors, 32)
        records[w] = {
            "model": sha,
            "adapter": checksum(adapter),
            "parameters": params + sum(x.size for x in factors.values()),
            "bytes": model.stat().st_size + adapter.stat().st_size,
        }
        print(
            w,
            records[w]["parameters"],
            records[w]["bytes"],
            plan["diagnostic"]["pairs"],
            flush=True,
        )
    c.save(
        DONE, cfg, {"plans": plans, "files": records}, lambda path: checked(path, True)
    )


def job():
    from campaign import Work

    return Work(
        "joint-budget-exports",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--joint-budget"),
        (j.DONE, FIT, a.g.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
