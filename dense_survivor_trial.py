"""Run independent predictive repairs with bitwise restoration of each cut."""

import os
import subprocess
import sys
from pathlib import Path

import dense_position_metrics as m
import dense_survivor_fit as s
from binding_portable import checksum
from skills_probe import digest
from width_study import read

v, c, p, n = s.v, s.c, s.p, s.n
LAYOUTS = s.cap.LAYOUTS
BASE, RESET = "unrepaired", "reopen"
ORDER = (BASE, *s.ARMS, RESET)
ROOT = s.ROOT / "trial"
DONE = ROOT / "errors.json"


def key(k, arm):
    if k not in LAYOUTS or arm not in ORDER:
        raise ValueError("Invalid variant")
    return k + "/" + arm


def marker(k, arm, mode):
    if mode not in m.t.MODES:
        raise ValueError("Invalid task")
    return ROOT / (key(k, arm).replace("/", "-") + "-" + mode + ".json")


def path(k, arm):
    key(k, arm)
    return p.paths(k)[1] if arm in (BASE, RESET) else s.path(k, arm)


def config(name, mode, inputs=None):
    k, arm = name.split("/")
    marker(k, arm, mode)
    cfg = v.config(k, mode, inputs)
    if arm in s.ARMS:
        cfg["adapter"] = s.records()["weights"][s.key(k, arm)]
    return {
        **cfg,
        "role": "predict-" + k + "-" + arm,
        "driver": checksum(Path(__file__)),
        "fit": read(s.DONE)["digest"],
        "panel_id": read(n.SEAL)["digest"],
    }


def checked(name, mode, file=None, inputs=None):
    k, arm = name.split("/")
    dest = marker(k, arm, mode)
    cfg = config(name, mode, inputs)
    if mode == v.TRACE:
        data = c.load(file or dest, cfg)
        raw = dest.with_suffix(".bin")
        if raw.stat().st_size != n.N * n.STRIDE or checksum(raw) != data["states"]:
            raise ValueError("Changed states")
        if arm == RESET and data != read(marker(k, BASE, mode))["data"]:
            raise ValueError("Changed replay")
        return data
    prev = read(marker(k, arm, v.TRACE if mode == v.TOOLS else v.TOOLS))
    if digest(prev["data"]) != prev["digest"] or any(
        cfg[j] != prev["config"][j]
        for j in ("model", "adapter", "fit", "panel_id", "driver")
    ):
        raise ValueError("Changed experiment")
    doc = read(file or dest)
    if arm in (BASE, RESET):
        style = "direct" if mode == v.TOOLS else "reserve"
        if v.t.replay(doc, style) != v.t.replay(read(v.marker(k, mode)), style):
            raise ValueError("Restoration failed")
    if mode == v.TOOLS:
        return v.t.groups(doc, cfg)
    inputs = inputs or v.h.dataset()
    qs, games, _ = inputs[0]
    v.h.live.verify_panel_inputs(cfg, inputs[0])
    _, pairs, groups = v.h.live.check_panel(doc, cfg, qs, games)
    if len(groups) != 7 or any(len(g) != 16 for g in groups.values()):
        raise ValueError("Incomplete draw")
    out = {domain: {j for j in ids if pairs[j]} for domain, ids in groups.items()}
    out["unaided"] = set.union(*(out[d] for d in v.h.UNAIDED))
    out["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    return out


def capture(k, arm, cfg, dest):
    n.sealed()
    ids = n.inputs()
    payload = (
        str(len(ids))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in ids)
    )
    log = dest.with_suffix(".log")
    tmp = dest.with_suffix(".partial")
    raw = dest.with_suffix(".bin")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    with log.open("wb") as fp:
        subprocess.run(
            [n.EXE, p.paths(k)[0], path(k, arm), tmp, "4", n.ON, "unused"],
            env=env,
            input=payload,
            text=True,
            stderr=fp,
            check=True,
        )
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or tmp.stat().st_size != n.N * n.STRIDE
        or checksum(path(k, arm)) != cfg["adapter"]
        or checksum(p.paths(k)[0]) != cfg["model"]
    ):
        raise ValueError("Unverified deployment")
    tmp.replace(raw)
    if arm == BASE:
        v.traced(k)
        with (
            raw.open("rb") as a,
            v.marker(k, v.TRACE).with_suffix(".bin").open("rb") as b,
        ):
            for _ in range(256):
                if a.read(n.STRIDE) != b.read(n.STRIDE):
                    raise ValueError("Previous trace changed")
    else:
        with (
            raw.open("rb") as a,
            marker(k, BASE, v.TRACE).with_suffix(".bin").open("rb") as b,
        ):
            for j in range(n.N):
                for fp in (a, b):
                    fp.seek(j * n.STRIDE)
                if a.read(n.ROW) != b.read(n.ROW):
                    raise ValueError("Input changed before the first down projection")
    c.save(
        dest,
        cfg,
        {"states": checksum(raw)},
        lambda file: checked(key(k, arm), v.TRACE, file),
    )


def run(k, arm, mode):
    dest = marker(k, arm, mode)
    ROOT.mkdir(exist_ok=True, parents=True)
    name = key(k, arm)
    if dest.exists():
        return checked(name, mode)
    inputs = v.h.dataset() if mode == v.THINK else None
    cfg = config(name, mode, inputs)
    model = p.paths(k)[0]
    tool = path(k, arm)
    if checksum(tool) != cfg["adapter"] or checksum(model) != cfg["model"]:
        raise ValueError("Wrong deployment")
    if mode == v.TRACE:
        return capture(k, arm, cfg, dest)
    if mode == v.TOOLS:
        return v.t.evaluate(name, mode, model, dest, tool, config, checked)
    tmp = dest.with_suffix(".pending.json")
    v.h.live.run_plan(
        tmp,
        cfg,
        model_path=model,
        executable=v.t.search.c.m.runtime.SERVER,
        adapter=tool,
        panel_inputs=inputs[0],
    )
    if checksum(tool) != cfg["adapter"] or checksum(model) != cfg["model"]:
        raise ValueError("Deployment changed")
    result = checked(name, mode, tmp, inputs)
    tmp.replace(dest)
    print(
        "Verified reasoning",
        name,
        {j: len(ids) for j, ids in result.items()},
        flush=True,
    )


def spec():
    return {
        "source": checksum(Path(__file__)),
        "measure": checksum(Path(m.__file__)),
        "parent": read(n.marker(n.WIDE, n.WIDE))["digest"],
        "trials": [
            read(marker(k, arm, v.TRACE))["digest"] for k in LAYOUTS for arm in ORDER
        ],
    }


def errors(file=DONE):
    data = c.load(file, spec())
    if set(data) != {key(k, arm) for k in LAYOUTS for arm in ORDER}:
        raise ValueError("Missing trial")
    for k in LAYOUTS:
        if data[key(k, BASE)] != data[key(k, RESET)]:
            raise ValueError("Restoration failed")
    for scores in data.values():
        if set(scores) != set(m.SETS) or any(
            len(row) != 2 or not all(0 <= a < 1e10 for a in row)
            for row in scores.values()
        ):
            raise ValueError("Missing comparisons")
    return data


def summarize():
    import numpy as np

    if DONE.exists():
        return errors()
    cfg = spec()
    parent = m.trace(m.PROBE, n.WIDE, n.WIDE)[1]
    rows = {}
    for k in LAYOUTS:
        for arm in ORDER:
            name = key(k, arm)
            checked(name, v.TRACE)
            buf = np.memmap(
                marker(k, arm, v.TRACE).with_suffix(".bin"),
                dtype="<f4",
                mode="r",
                shape=(n.N, n.STRIDE // 4),
            )
            delta = buf[:, 51 * 3072 : 52 * 3072].astype("d") - parent
            rows[name] = {
                g: fn(parent[j], delta[j])
                for g, j, fn in zip(
                    m.SETS, m.SPLITS, (p.f.losses, m.reasoning), strict=True
                )
            }
            print(name, rows[name], flush=True)
    c.save(DONE, cfg, rows, errors)


def jobs(mode):
    from campaign import Work

    prev = {
        v.TRACE: s.DONE,
        v.TOOLS: DONE,
        v.THINK: marker(LAYOUTS[-1], RESET, v.TOOLS),
    }[mode]
    for k in LAYOUTS:
        for arm in ORDER:
            dest = marker(k, arm, mode)
            deps = [prev]
            if mode != v.TRACE:
                deps.append(v.marker(k, mode))
            yield Work(
                "survivor-" + mode + "-" + k + "-" + arm,
                dest,
                (*c.d.job().command[:-2], "dense_survivor_trial.py", k, arm, mode),
                tuple(deps),
            )
            prev = dest
    if mode == v.TRACE:
        yield Work(
            "survivor-scores",
            DONE,
            ("./torch-run", "dense_survivor_trial.py", "summarize"),
            (prev,),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["summarize"]:
            summarize()
        else:
            run(*sys.argv[1:])
