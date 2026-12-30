"""Quantify the coordinate transplant and grade the files without any donor."""

import math
import sys
from pathlib import Path

import dense_position_metrics as m
import dense_route_native as a
from binding_portable import checksum
from skills_probe import digest
from width_study import read

n, v, c, p, f = a.n, a.v, a.c, a.p, a.f
ROOT = a.ROOT / "scores"
DONE = ROOT / "probes.json"
ORDER = (*f.ARMS, a.RESET)
MODES = (v.TOOLS, v.THINK)


def key(k, arm):
    if k not in f.LAYOUTS or arm not in ORDER:
        raise ValueError("Transplants cannot be deployed")
    return k + "/" + arm


def marker(k, arm, mode):
    if mode not in MODES:
        raise ValueError("Unknown skill")
    return ROOT / (key(k, arm).replace("/", "-") + "-" + mode + ".json")


def inputs():
    return [(a.PARENT, a.PARENT), *((k, arm) for k in f.LAYOUTS for arm in a.ARMS)]


def spec():
    return {
        "source": checksum(Path(__file__)),
        "metric": checksum(Path(m.__file__)),
        "seal": read(a.SEAL)["digest"],
        "runs": [read(a.marker(k, arm))["digest"] for k, arm in inputs()],
    }


def action(row):
    yes, no, third, value = row
    tokens = [a.TOKENS["YES"], a.TOKENS["NO"], int(third)]
    if (
        not 0 <= third < 131072
        or int(third) != third
        or len(set(tokens)) != 3
        or not all(math.isfinite(x) for x in row)
    ):
        raise ValueError("Invalid ranking")
    return max(zip((yes, no, value), tokens, strict=True), key=lambda z: (z[0], -z[1]))[
        1
    ]


def vectors(k, arm):
    import numpy as np

    a.checked(k, arm)
    buf = np.memmap(
        a.marker(k, arm).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(n.N, n.STRIDE // 4),
    )
    hits = [
        action(row) == target
        for row, target in zip(buf[192:256, -4:], a.labels(), strict=True)
    ]
    return buf[:, 51 * 3072 : 52 * 3072].astype("d"), hits


def metrics(file=DONE):
    data = c.load(file, spec())
    if not 0 <= data["wide"] <= 64 or set(data) != {"wide", *f.LAYOUTS}:
        raise ValueError("Wrong reference")
    for k in f.LAYOUTS:
        if set(data[k]) != set(a.ARMS):
            raise ValueError("Missing measurements")
        for arm, entry in data[k].items():
            hits, gain, loss, scores = entry
            if not (
                0 <= hits <= 64
                and 0 <= gain <= 64 - data["wide"]
                and 0 <= loss <= data["wide"]
                and hits == data["wide"] + gain - loss
            ):
                raise ValueError("Unpaired scores")
            if len(scores) != 2 or any(
                len(z) != 3
                or not all(math.isfinite(j) for j in z)
                or z[0] > 1
                or min(z[1:]) < 0
                for z in scores
            ):
                raise ValueError("Invalid residuals")
            if arm in (a.SELF, a.RESET) and entry != data[k][f.RAW]:
                raise ValueError("Inexact replay")
    return data


def measure():
    if DONE.exists():
        return metrics()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    parent, answers = vectors(a.PARENT, a.PARENT)
    data = {"wide": sum(answers)}
    for k in f.LAYOUTS:
        records = {}
        base = None
        for arm in a.ARMS:
            x, hits = vectors(k, arm)
            if arm == f.RAW:
                base = x
            scores = []
            for sl, fn in zip(m.SPLITS, (p.f.losses, m.reasoning), strict=True):
                error = x[sl] - parent[sl]
                scores.append(
                    [1 - m.ratio(error, base[sl] - parent[sl]), *fn(parent[sl], error)]
                )
            gain = sum(h and not old for h, old in zip(hits, answers, strict=True))
            loss = sum(old and not h for h, old in zip(hits, answers, strict=True))
            records[arm] = [sum(hits), gain, loss, scores]
            print(k, arm, records[arm], flush=True)
        data[k] = records
    c.save(DONE, cfg, data, metrics)


def config(name, mode, inputs=None):
    k, arm = name.split("/")
    marker(k, arm, mode)
    cfg = v.config(k, mode, inputs)
    ref = a.config(k, arm)
    if cfg["model"] != ref["model"]:
        raise ValueError("Changed compact base")
    return {
        **cfg,
        "driver": checksum(Path(__file__)),
        "role": "route-" + k + "-" + arm,
        "adapter": ref["adapter"],
        "probes": read(DONE)["digest"],
    }


def checked(name, mode, file=None, inputs=None):
    k, arm = name.split("/")
    doc = read(file or marker(k, arm, mode))
    cfg = config(name, mode, inputs)
    prev = read(a.marker(k, arm) if mode == v.TOOLS else marker(k, arm, v.TOOLS))
    if digest(prev["data"]) != prev["digest"] or any(
        cfg[j] != prev["config"][j] for j in ("model", "adapter")
    ):
        raise ValueError("Changed adapter")
    if arm == a.RESET:
        style = "direct" if mode == v.TOOLS else "reserve"
        if v.t.replay(doc, style) != v.t.replay(read(marker(k, f.RAW, mode)), style):
            raise ValueError("Changed actions or play")
    if mode == v.TOOLS:
        return v.t.groups(doc, cfg)
    inputs = inputs or v.h.dataset()
    qs, games, _ = inputs[0]
    v.h.live.verify_panel_inputs(cfg, inputs[0])
    _, pairs, groups = v.h.live.check_panel(doc, cfg, qs, games)
    if len(groups) != 7 or any(len(g) != 16 for g in groups.values()):
        raise ValueError("Incomplete reasoning")
    out = {domain: {j for j in ids if pairs[j]} for domain, ids in groups.items()}
    out["unaided"] = set.union(*(out[d] for d in v.h.UNAIDED))
    out["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    return out


def run(k, arm, mode):
    dest = marker(k, arm, mode)
    name = key(k, arm)
    if dest.exists():
        return checked(name, mode)
    panel = v.h.dataset() if mode == v.THINK else None
    cfg = config(name, mode, panel)
    base, tool = a.paths(k, arm)

    def verify():
        if checksum(base) != cfg["model"] or checksum(tool) != cfg["adapter"]:
            raise ValueError("Changed deployment")

    verify()
    if mode == v.TOOLS:
        return v.t.evaluate(name, mode, base, dest, tool, config, checked)
    tmp = dest.with_suffix(".pending.json")
    v.h.live.run_plan(
        tmp,
        cfg,
        model_path=base,
        executable=v.t.search.c.m.runtime.SERVER,
        adapter=tool,
        panel_inputs=panel[0],
    )
    verify()
    result = checked(name, mode, tmp, panel)
    tmp.replace(dest)
    print(
        "Verified reasoning",
        name,
        {j: len(ids) for j, ids in result.items()},
        flush=True,
    )


def score_job():
    from campaign import Work

    return Work(
        "route-response",
        DONE,
        ("./torch-run", "dense_route_trial.py", "measure"),
        (a.marker(f.LAYOUTS[-1], a.RESET),),
    )


def jobs(mode):
    from campaign import Work

    prev = DONE if mode == v.TOOLS else marker(f.LAYOUTS[-1], a.RESET, v.TOOLS)
    for k in f.LAYOUTS:
        for arm in ORDER:
            dest = marker(k, arm, mode)
            deps = (prev, v.marker(p.BASE, mode))
            yield Work(
                "route-adapter-" + mode + "-" + k + "-" + arm,
                dest,
                (*c.d.job().command[:-2], "dense_route_trial.py", k, arm, mode),
                deps,
            )
            prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["measure"]:
            measure()
        else:
            run(*sys.argv[1:])
