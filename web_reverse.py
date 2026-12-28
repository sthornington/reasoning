"""Reverse exactly one of two shared exchanges in each full-command student."""

import argparse

import web_exchange as w
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, t = w.s, w.t
ARMS = {"14B": ("undoearly", "undolate"), "8B": ("eundoearly", "eundolate")}


def keys(guide):
    return [f"track-24-{v}" for v in ARMS[guide]]


def source(guide):
    return s.f.keys(24, guide)[0]


def teacher_for(tag):
    return next(g for g, names in ARMS.items() if tag in names)


def marker(guide):
    if guide not in ARMS:
        raise ValueError("Unknown guide")
    return t.ROOT / ("web-reverse-" + guide + ".json")


def reverse(drops, move):
    i, u, v = move
    if u not in drops[i] or v in drops[i]:
        raise ValueError("Required exchange missing")
    plan = s.u.move(drops, move, True)
    if s.u.changes(drops, plan) != [[i, v, u]] or s.u.move(plan, move) != drops:
        raise ValueError("Unmatched reversal")
    return plan


def inputs(guide):
    discovery = read(w.DONE)
    w.verify(discovery, *w.inputs())
    cfg, arms = s.inputs(guide)
    orig = arms[source(guide)]
    return {
        **t.spec(24),
        "version_reverse": 1,
        "guide": guide,
        "start": orig["sha256"],
        "search": cfg["previous"],
        "cross": discovery["digest"],
        "edits": keys(guide),
        "moves": w.MOVES,
        "tokens_reason": s.p.TOKENS,
    }, orig


def verify(guide, doc, cfg, orig):
    records = doc["data"]
    if (
        doc["config"] != cfg
        or digest(records) != doc["digest"]
        or set(records) != {source(guide), *keys(guide)}
    ):
        raise ValueError("Changed experiment")
    start = records[source(guide)]
    if any(start[k] != orig[k] for k in ("sha256", "drop")) or [
        v["actions"] for v in start["physical"]
    ] != [v["actions"] for v in orig["physical"]]:
        raise ValueError("Changed full-command scores")
    for k, move in zip(keys(guide), w.MOVES, strict=True):
        r = records[k]
        plan = reverse(orig["drop"], move)
        manifest = {
            **t.spec(24),
            "format": k,
            "sha256": r["sha256"],
            "plan": digest([{k: {"drop": v}} for v in plan]),
        }
        if (
            r["drop"] != plan
            or t.path(k).stat().st_size != cfg["bytes"]
            or read(t.path(k).with_suffix(".json")) != manifest
        ):
            raise ValueError("Different transfer")
    if len({r["sha256"] for r in records.values()}) != 3:
        raise ValueError("Repeated model")
    for r in records.values():
        if len(r["physical"]) != 2:
            raise ValueError("Missing fold")
        for panel in r["physical"]:
            s.p.metrics(panel)
    return records


def checked(k):
    guide = teacher_for(t.role(k)[1])
    cfg, orig = inputs(guide)
    return {**cfg, **verify(guide, read(marker(guide)), cfg, orig)[k]}


def run(guide):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, orig = inputs(guide)
    base = source(guide)

    def validate():
        if (
            checksum(t.b.o.path(t.b.SOURCE)) != cfg["parent"]
            or checksum(t.path(base)) != cfg["start"]
        ):
            raise ValueError("Changed donor")

    validate()
    records = {}
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        folds = s.p.prepare(engine)

        def assess():
            return [s.p.measure(engine, f) for f in folds]

        prior = s.p.measure(engine, folds[0])
        with s.f.z.w.decoded(engine, gg, t.path(base), orig["drop"], True):
            records[base] = {
                "drop": orig["drop"],
                "sha256": orig["sha256"],
                "physical": assess(),
            }
        for k, move in zip(keys(guide), w.MOVES, strict=True):
            plan = reverse(orig["drop"], move)
            with t.rollback(engine) as weights:
                for layer, params, drops in zip(
                    t.core.layers_of(engine), weights, plan, strict=True
                ):
                    t.core.assign(layer, t.gather(params, drops, t.b.BLOCK))
                scores = assess()
                sha = t.save_reload(engine, gg, k, plan)
                if scores != assess():
                    raise ValueError("Reload changed answers")
                records[k] = {"drop": plan, "sha256": sha, "physical": scores}
                print(k, "checked", flush=True)
            if s.p.measure(engine, folds[0]) != prior:
                raise ValueError("Failed rollback")
    validate()
    doc = {"config": cfg, "data": records, "digest": digest(records)}
    verify(guide, doc, *inputs(guide))
    write(marker(guide), doc)


def job(guide):
    from campaign import Work

    return Work(
        "web-reverse-" + guide,
        marker(guide),
        ("./torch-run", "web_reverse.py", guide),
        (w.DONE, s.f.marker(24, guide)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guide", choices=ARMS)
    run(parser.parse_args().guide)
