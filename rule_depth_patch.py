"""Separate context loss from final-position damage using live source states."""

import math
import subprocess
import sys
import time
from pathlib import Path

import rule_depth_trial as trial
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

fit, r = trial.fit, trial.r
ROOT = fit.ROOT / "patches"
CPP = Path("rule_depth_patch.cpp")
EXE = ROOT / "patch"
FILES = ("repair", "paired")
LOGIC = ("Confirmation", "Fourth")
COUNTS = {
    "Confirmation": 144,
    "Fourth": 144,
    "Requests": 24,
    "Verdict": 12,
    "Other": 24,
}
BASIC = ("source", "native", "last", "prefix")
PAIRED = ("mean", "contrast", "other")


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown recipient")
    return ROOT / (k + ".json")


def job(k):
    from campaign import Work

    prior = trial.job(k, "short")
    return Work(
        "rule-depth-patch-" + k,
        marker(k),
        (*prior.command[:5], "rule_depth_patch.py", k),
        (prior.marker,),
    )


def plan():
    groups = r.trial.test.inputs("direct")
    if digest(groups) != read(r.trial.marker("project", "logic"))["config"]["inputs"]:
        raise ValueError("Changed inputs")
    tokens = dict(zip(r.b.m.r.NAMES, r.model.NAMES, strict=True))
    result = []
    for name, n in COUNTS.items():
        rows = groups[name + " extended" if name in LOGIC else name]
        if len(rows) != n or any(
            len(v) > 512 or v[-4:] != [34, 35, 6566, 1058] for v, _ in rows
        ):
            raise ValueError("Wrong prompt boundary")
        if name in LOGIC:
            for (a, y), (b, z) in zip(rows[::2], rows[1::2], strict=True):
                if y == z or sum(u != v for u, v in zip(a, b, strict=True)) != 2:
                    raise ValueError("Unmatched contrast")
                result.append((name, [(a, tokens[y]), (b, tokens[z])]))
        else:
            result.extend((name, [(seq, None)]) for seq, _ in rows)
    return result


def config(k):
    marker(k)
    parent = read(fit.DONE)
    if parent["data"]["start"] != 5 or parent["digest"] != digest(parent["data"]):
        raise ValueError("Wrong source cut")
    rec = read((fit if k == "repair" else trial.pair).DONE)
    if rec["digest"] != digest(rec["data"]):
        raise ValueError("Changed weights")
    sha = rec["data"]["files"][k]["sha256"]
    direct = read(trial.marker(k, "short"))
    if direct["config"]["model"] != sha or direct["digest"] != digest(direct["data"]):
        raise ValueError("Changed recipient")
    cases = plan()
    return {
        "version": 1,
        "model": sha,
        "source": parent["config"]["source"],
        "decoder": digest(CPP.read_text()),
        "layout": digest(cases),
        "libs": fit.t.config()[0]["libs"],
    }, cases


def payload(cases):
    fields = [len(cases)]
    for _, rows in cases:
        fields.append(len(rows))
        for seq, _ in rows:
            fields.extend([len(seq), *seq])
    return (" ".join(map(str, fields)) + "\n").encode()


def methods(name):
    return (*BASIC, *(PAIRED if name in LOGIC else ()), "full")


def parse(text, cases):
    lines = iter(text.splitlines())
    results = {}
    for name, rows in cases:
        for _ in rows:
            for key in methods(name):
                parts = next(lines, "").split()
                if len(parts) != 3 or parts[0] != key:
                    raise ValueError("Missing treatment")
                results.setdefault(name, {}).setdefault(key, []).append(
                    [int(parts[1]), float(parts[2])]
                )
            if next(lines, None) != "RESTORED":
                raise ValueError("Missing rollback")
    if next(lines, None) is not None:
        raise ValueError("Extra decisions")
    return results


def validate(results, counts=COUNTS):
    if set(results) != set(counts):
        raise ValueError("Missing evaluation")
    for name, n in counts.items():
        group = results[name]
        if set(group) != set(methods(name)):
            raise ValueError("Missing comparison")
        for rows in group.values():
            if len(rows) != n or any(
                type(tok) is not int or not 0 <= tok < 131072 or not 0 <= kl < math.inf
                for tok, kl in rows
            ):
                raise ValueError("Invalid predictions")
        for (src, v), (dst, w) in zip(group["source"], group["full"], strict=True):
            if src != dst or v != 0 or w > 1e-5:
                raise ValueError("Source reconstruction failed")


def checked(k):
    cfg, cases = config(k)
    doc = read(marker(k))
    data = doc["data"]
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or not 0 < data["seconds"] < math.inf
    ):
        raise ValueError("Changed comparison")
    validate(data["results"])
    return data["results"], cases


def run(k):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = fit.path(k)
    parent = r.model.path("project")
    cfg, cases = config(k)

    def verify():
        if checksum(path) != cfg["model"] or checksum(parent) != cfg["source"]:
            raise ValueError("Weight change")

    verify()
    r.test.t.build(CPP, EXE)
    with marker(k).with_suffix(".log").open("wb") as log:
        start = time.monotonic()
        p = subprocess.run(
            [str(EXE), str(parent), str(path), "gpu"],
            input=payload(cases),
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
        sec = time.monotonic() - start
    results = parse(p.stdout.decode("ascii"), cases)
    validate(results)
    verify()
    if config(k)[0] != cfg:
        raise ValueError("Changed experiment")
    data = {"results": results, "seconds": sec}
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    checked(k)
    print("Verified", k, len(cases), round(sec, 2))


if __name__ == "__main__":
    run(sys.argv[1])
