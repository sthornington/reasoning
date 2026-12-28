"""Repeat the premise intervention with an independent 8B teacher."""

import argparse
import gc
import json
import math
from functools import partial

import writer_delta as d
from inquiry import write
from skills_probe import digest
from width_study import read

w, t = d.w, d.t
ROLE = "middle"
CONDITIONS = ("plain", *d.SIGNS)


def keys(n):
    return [f"track-{n}-eight{arm}" for arm in CONDITIONS]


def marker(n):
    return t.marker(n).with_name(f"writer-teacher-{n}.json")


def job(n):
    from campaign import Work

    return Work(
        f"writer-teacher-{n}",
        marker(n),
        ("./torch-run", "writer_teacher.py", str(n)),
        (d.marker(n),),
    )


def config(n):
    d.checked(d.keys(n)[0])
    return {
        **d.config(n),
        "teacher_swap": 1,
        "guide": list(w.MODELS[ROLE]),
        "counterpart": read(d.marker(n))["digest"],
        "conditions": list(CONDITIONS),
    }


def objectives(n, targets):
    other = targets["partner"][: w.FIT]
    normalizer = d.power(targets["guide"][: w.FIT], other)
    ordinary, *signed = keys(n)
    funcs = {ordinary: None}
    for key, sign in zip(signed, d.SIGNS.values(), strict=True):
        funcs[key] = partial(d.objective, other=other, sign=sign, normalizer=normalizer)
    return funcs, normalizer


def verify(n, doc, cfg):
    data = w.verify(n, doc, cfg, files_expected=keys(n), hold=2 * w.HOLD)
    previous = read(d.marker(n))["data"]
    other = {cfg["reference"], *(v["sha256"] for v in previous["edits"].values())}
    if (
        data["lengths"] != previous["lengths"]
        or len(data["held_work"]) != 64
        or not 0 < data["power"] <= 2.00001
        or not math.isfinite(data["power"])
        or any(v["sha256"] in other for v in data["edits"].values())
    ):
        raise ValueError("Unmatched teacher replication")
    return data


def checked(key):
    n, _ = t.role(key)
    if key not in keys(n):
        raise ValueError("Wrong teacher")
    cfg = config(n)
    data = verify(n, read(marker(n)), cfg)
    return {**cfg, **data["edits"][key]}


def run(n):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(n)
    drops = t.checked(w.pg.base(n))["drop"]
    with torch.no_grad():
        qs, work = w.contexts(n, cfg, drops, encode=d.prompts)
        lengths = list(map(len, work))
        if lengths != read(d.marker(n))["data"]["lengths"]:
            raise ValueError("Unmatched work")
        gc.collect()
        torch.cuda.empty_cache()
        targets = w.targets(qs, work, encode=d.prompts, control=False, guide=ROLE)
    funcs, power = objectives(n, targets)
    with card_focus.deployed(t.b.SOURCE) as (engine, g):
        data = w.experiment(
            engine, g, n, cfg, qs, work, targets, drops, objectives=funcs
        )
    if w.checksum(t.path(w.pg.base(n))) != cfg["cut"]:
        raise ValueError("Original changed")
    data.update(lengths=lengths, power=power, held_work=digest(work[w.FIT :]))
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(n, json.loads(json.dumps(doc)), config(n))
    write(marker(n), doc)
    checked(keys(n)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=t.WIDTHS)
    run(parser.parse_args().n)
