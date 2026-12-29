"""Check identical inputs to a surviving FFN and capture a missing donor residual."""

import sys
from collections import Counter

import rule_chain_states as states
import rule_joint_trial as trial
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = trial.span.ROOT / "restore"
DONORS = {"plus13": "low2", "plus17": "low2", "open2": "omit6", "span2": "omit6"}
BASES = tuple(DONORS)
HIDDEN = 3072
WIDTH = trial.fit.WIDTH
STRIDE = HIDDEN + WIDTH


def root(k):
    if k not in DONORS:
        raise ValueError("Invalid recipient")
    return ROOT / k


def marker(k):
    return root(k) / "captured.json"


def job(k):
    from campaign import Work

    deps = [
        trial.job(k, "direct").requires[0],
        trial.study(DONORS[k]).DONE,
        trial.marker(k, "direct"),
        states.DONE,
    ]
    return Work(
        "rule-restore-trace-" + k,
        marker(k),
        (*states.job().command[:-1], "rule_restore_trace.py", k),
        tuple(deps),
    )


def site(donor, recipient):
    if not set(donor) < set(recipient) or len(recipient) != len(donor) + 1:
        raise ValueError("Expected one additional deletion")
    (gap,) = set(recipient) - set(donor)
    physical = gap - 1 - sum(v < gap for v in donor)
    if gap - 1 in donor or not 5 <= physical < 24 - len(donor):
        raise ValueError("Missing boundary")
    return gap, physical


def material():
    rows = states.j.g.t.calibration()
    training = [r for r in rows if r[1] == "fit"]
    held = [r for r in rows if r[1] != "fit"]
    if (
        len(training) != 44
        or len(held) != 44
        or sum(len(r[3]) for r in training) != 1023
    ):
        raise ValueError("Calibration changed")
    return training + held


def control(k):
    anchor = DONORS[k]
    base = read(trial.study(k).DONE)
    donor = read(trial.study(anchor).DONE)
    for doc in (base, donor):
        if doc["digest"] != digest(doc["files"]):
            raise ValueError("Changed file inventory")
    if k in trial.factor.ARMS:
        cuts = trial.factor.CELLS
        if (
            read(trial.protect.SCORES)["data"]["choices"][anchor]["layout"]
            != cuts[anchor]
        ):
            raise ValueError("Different donor")
    else:
        cuts = trial.cube.CELLS
        if base["config"]["layouts"][k] != cuts[k]:
            raise ValueError("Different recipient")
    gap, layer = site(cuts[anchor], cuts[k])
    rows = material()
    return {
        "version": 1,
        "recipient": base["files"][k]["sha256"],
        "donor": donor["files"][anchor]["sha256"],
        "before": cuts[anchor],
        "after": cuts[k],
        "missing": gap,
        "layer": layer,
        "trace": digest(read(states.DONE)),
        "cases": digest(rows),
        "positions": sum(len(r[3]) for r in rows),
    }


def checked(k, verify=False):
    doc = read(marker(k))
    cfg = control(k)
    traces = doc["traces"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(traces)
        or set(traces) != {"before", "after", "student"}
        or traces["before"] != traces["student"]
    ):
        raise ValueError("Inconsistent calibration")
    if verify:
        for field, expected in traces.items():
            f = root(k) / (field + ".bin")
            if (
                f.stat().st_size != cfg["positions"] * 4 * STRIDE
                or checksum(f) != expected
            ):
                raise ValueError("Changed trace")
    return cfg


def positions(rows):
    # Each position belongs to precisely one prompt, task, split and stage.
    positions = []
    for i, (kind, split, seq, indices, n) in enumerate(rows):
        end = len(seq) - n
        groups = [
            "context" if j < end else "opening" if j == end else "later"
            for j in indices
        ]
        if (
            indices != sorted(set(indices))
            or not indices
            or indices[0] < 0
            or indices[-1] >= len(seq)
            or groups.count("opening") != 1
        ):
            raise ValueError("Bad sampled positions")
        size = Counter(groups)
        for p in groups:
            positions.append((i, kind, split, p, 1 / (len(size) * size[p])))
    return positions


def run(k):
    out = root(k)
    out.mkdir(exist_ok=True, parents=True)
    cfg = control(k)
    rows = material()
    if states.checked() != rows[:44] or len(positions(rows)) != cfg["positions"]:
        raise ValueError("Different training data")
    # The earlier capture utility uses the fit flag to request features at
    # sampled positions. Preserve the actual split separately in material().
    batch = [(kind, "fit", seq, ids, n) for kind, _, seq, ids, n in rows]
    paths = [trial.study(name).path(name) for name in (DONORS[k], k)]

    def verify():
        if (
            any(
                checksum(path) != cfg[field]
                for path, field in zip(paths, ("donor", "recipient"), strict=True)
            )
            or control(k) != cfg
        ):
            raise ValueError("Different model")

    verify()
    result = {}
    for field, idx, offset in (("before", 0, 0), ("after", 0, 1), ("student", 1, 0)):
        f = out / (field + ".bin")
        states.capture(
            paths[idx], batch, f, len(cfg["before"]) + idx, cfg["layer"] + offset
        )
        result[field] = checksum(f)
        print("Captured", field, cfg["positions"], flush=True)
    verify()
    if result["before"] != result["student"] or result["before"] == result["after"]:
        raise ValueError("Residual or feature mismatch")
    write(marker(k), {"config": cfg, "traces": result, "digest": digest(result)})
    checked(k, True)
    print("Verified identical inputs", k, cfg["layer"], cfg["missing"])


if __name__ == "__main__":
    run(sys.argv[1])
