"""Evaluate fixed-width refits on identical probes, catalog decisions and games."""

import os
import subprocess
import sys
from pathlib import Path

import dense_initial_fit as initial
import dense_position_fit as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

n, p, c, e, v = f.n, f.p, f.c, f.e, f.n.v
ROOT = f.ROOT / "trial"
ARMS = (*f.ARMS, n.OFF, n.RESET)
MODES = (v.TRACE, v.TOOLS, v.THINK)
RESTORE = "restore"
INITIAL = (*initial.ARMS, RESTORE)
CONTROLS = {n.OFF: n.OFF, n.RESET: n.RESET, RESTORE: n.RESET}


def arm_name(k, arm):
    if k not in e.LAYOUTS or arm not in (*ARMS, *INITIAL):
        raise ValueError("Invalid transfer")
    return k + "/" + arm


def marker(k, arm, mode):
    if mode not in MODES:
        raise ValueError("Unknown task")
    return ROOT / (arm_name(k, arm).replace("/", "-") + "-" + mode + ".json")


def path(k, arm):
    arm_name(k, arm)
    if arm in CONTROLS:
        return n.paths(k, CONTROLS[arm])[1]
    if arm in INITIAL:
        return initial.path(k, arm)
    return f.path(k, arm)


def config(key, mode, inputs=None):
    k, arm = key.split("/")
    arm_name(k, arm)
    updater = initial if arm in INITIAL else f
    identity = (
        n.identity(k, CONTROLS[arm])[1]
        if arm in CONTROLS
        else updater.files()["weights"][updater.key(k, arm)]
    )
    return {
        **v.config(k, mode, inputs),
        "driver": checksum(Path(__file__)),
        "role": ("initial-" if arm in INITIAL else "context-") + k + "-" + arm,
        "adapter": identity,
        "sample": read(n.SEAL)["digest"],
        "updater": read(updater.DONE)["digest"],
    }


def checked(key, mode, file=None, inputs=None):
    k, arm = key.split("/")
    dest = marker(k, arm, mode)
    cfg = config(key, mode, inputs)
    if mode == v.TRACE:
        data = c.load(file or dest, cfg)
        raw = dest.with_suffix(".bin")
        if raw.stat().st_size != n.N * n.STRIDE or checksum(raw) != data["states"]:
            raise ValueError("Changed trace")
        if (
            arm in CONTROLS
            and data["states"] != read(n.marker(k, CONTROLS[arm]))["data"]["states"]
        ):
            raise ValueError("Failed restoration")
        return data
    doc = read(file or dest)
    prev = read(marker(k, arm, v.TRACE if mode == v.TOOLS else v.TOOLS))
    if (
        any(
            cfg[name] != prev["config"][name]
            for name in ("adapter", "model", "sample", "updater")
        )
        or digest(prev["data"]) != prev["digest"]
    ):
        raise ValueError("Changed model between phases")
    if mode == v.TOOLS:
        result = v.t.groups(doc, cfg)
        if arm in (n.RESET, RESTORE) and v.t.replay(doc, "direct") != v.t.replay(
            read(v.marker(k, mode)), "direct"
        ):
            raise ValueError("Changed actions")
        if (
            arm == n.OFF
            and e.mask_for(e.PICK) == 4
            and v.t.replay(doc, "direct")
            != v.t.replay(read(e.tool_marker(k, e.PICK)), "direct")
        ):
            raise ValueError("Changed block 2 test")
        return result
    if inputs is None:
        inputs = v.h.dataset()
    qs, games, _ = inputs[0]
    v.h.live.verify_panel_inputs(cfg, inputs[0])
    _, pairs, groups = v.h.live.check_panel(doc, cfg, qs, games)
    if len(groups) != 7 or any(len(s) != 16 for s in groups.values()):
        raise ValueError("Unmatched reasoning draws")
    if arm in (n.RESET, RESTORE) and v.t.replay(doc, "reserve") != v.t.replay(
        read(v.marker(k, mode)), "reserve"
    ):
        raise ValueError("Changed play or reasoning")
    result = {name: {j for j in ids if pairs[j]} for name, ids in groups.items()}
    result["unaided"] = set.union(*(result[domain] for domain in v.h.UNAIDED))
    result["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    return result


def measure(k, arm, dest):
    key = arm_name(k, arm)
    cfg = config(key, v.TRACE)
    model = p.paths(k)[0]
    adapter = path(k, arm)
    n.sealed()
    ids = n.inputs()
    payload = (
        str(len(ids))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in ids)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    log = dest.with_suffix(".log")
    raw = dest.with_suffix(".bin")
    tmp = dest.with_suffix(".partial")
    with log.open("wb") as out:
        subprocess.run(
            [n.EXE, model, adapter, tmp, "4", n.ON, n.donor(k)],
            env=env,
            input=payload,
            text=True,
            stderr=out,
            check=True,
        )
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or tmp.stat().st_size != n.N * n.STRIDE
        or checksum(model) != cfg["model"]
        or checksum(adapter) != cfg["adapter"]
    ):
        raise ValueError("Changed measurement")
    tmp.replace(raw)
    full = n.marker(k, n.ON).with_suffix(".bin")
    n.checked(k, n.ON)
    if arm in CONTROLS:
        n.checked(k, CONTROLS[arm])
    else:
        size = n.ROW * (n.SITE if arm == f.SITE or arm in INITIAL else 1)
        with full.open("rb") as parent, raw.open("rb") as trial:
            for j in range(n.N):
                for fp in (parent, trial):
                    fp.seek(j * n.STRIDE)
                if parent.read(size) != trial.read(size):
                    raise ValueError("Changed before intervention")
    c.save(dest, cfg, {"states": checksum(raw)}, lambda tmp: checked(key, v.TRACE, tmp))
    print("Verified native deployment", k, arm, n.N, flush=True)


def run(k, arm, mode):
    ROOT.mkdir(parents=True, exist_ok=True)
    key = arm_name(k, arm)
    dest = marker(k, arm, mode)
    if dest.exists():
        return checked(key, mode)
    model = p.paths(k)[0]
    tool = path(k, arm)
    if mode == v.TOOLS:
        return v.t.evaluate(key, mode, model, dest, tool, config, checked)
    inputs = v.h.dataset() if mode == v.THINK else None
    cfg = config(key, mode, inputs)
    if checksum(model) != cfg["model"] or checksum(tool) != cfg["adapter"]:
        raise ValueError("Model mismatch")
    if mode == v.TRACE:
        return measure(k, arm, dest)
    tmp = dest.with_suffix(".pending.json")
    v.h.live.run_plan(
        tmp,
        cfg,
        model_path=model,
        executable=v.t.search.c.m.runtime.SERVER,
        adapter=tool,
        panel_inputs=inputs[0],
    )
    scores = checked(key, mode, tmp, inputs)
    tmp.replace(dest)
    print(
        "Verified unaided decisions and play",
        key,
        {a: len(b) for a, b in scores.items()},
        flush=True,
    )


def jobs(mode, *, first=False):
    from campaign import Work

    reset = RESTORE if first else n.RESET
    prev = {
        v.TRACE: n.marker(e.LAYOUTS[-1], n.RESET),
        v.TOOLS: marker(e.LAYOUTS[-1], reset, v.TRACE),
        v.THINK: marker(e.LAYOUTS[-1], reset, v.TOOLS),
    }[mode]
    for k in e.LAYOUTS:
        for arm in INITIAL if first else ARMS:
            dest = marker(k, arm, mode)
            deps = [prev, initial.DONE if first else f.DONE]
            if mode == v.TOOLS:
                deps.append(e.tool_marker(k, "reopen"))
            elif mode == v.THINK:
                deps.append(v.marker(p.RESET, mode))
            yield Work(
                ("initial-" if first else "across-") + mode + "-" + k + "-" + arm,
                dest,
                (*c.d.job().command[:-2], "dense_position_trial.py", k, arm, mode),
                tuple(deps),
            )
            prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
