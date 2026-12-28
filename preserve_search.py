"""Test retained decisions while replaying physical exchanges from two teachers."""

import argparse
import itertools

import preserve_probe as p
import trade_undo as u
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

f = p.f
t = f.t
ARMS = {"14B": ("protect", "open"), "8B": ("eprotect", "eopen")}
WIDTH = 24
POOL = 5
BASE = f.z.w.pg.base(WIDTH)


def keys(teacher):
    return [f"track-{WIDTH}-{tag}" for tag in ARMS[teacher]]


def teacher_for(tag):
    return next(g for g, tags in ARMS.items() if tag in tags)


def marker(teacher):
    if teacher not in ARMS:
        raise ValueError("Unknown guide")
    return t.ROOT / ("preserve-" + teacher + ".json")


def inputs(teacher):
    full = f.keys(WIDTH, teacher)[0]
    source = f.marker(WIDTH, teacher)
    previous = read(source)
    arms = f.verify(WIDTH, teacher, previous, f.config(WIDTH, teacher))
    moves = u.changes(arms[BASE]["drop"], arms[full]["drop"])
    cfg = {
        **t.spec(WIDTH),
        "guard": 1,
        "guide": teacher,
        "keys": keys(teacher),
        "previous": previous["digest"],
        "local": arms[BASE]["sha256"],
        "edited": arms[full]["sha256"],
        "moves": moves,
        "fit": digest(p.questions()),
        "examples": p.TOKENS,
        "pool": POOL,
        "batch": f.z.BATCH,
    }
    if (
        len(moves) <= POOL
        or plan(arms[BASE]["drop"], moves, list(range(len(moves))))
        != arms[full]["drop"]
    ):
        raise ValueError("Incomplete starting moves")
    return cfg, arms


def plan(base, moves, idx):
    for i in idx:
        base = u.move(base, moves[i])
    return base


def combinations(start, single):
    # Use two slots for the best compatible changes, then fill by tool loss.
    order = sorted(range(len(single)), key=lambda i: p.metrics(single[i])[0])
    top = [i for i in order if not any(p.losses(start, single[i]))][:2]
    top = sorted((top + [i for i in order if i not in top])[:POOL])
    return [
        list(s) for n in range(2, len(top) + 1) for s in itertools.combinations(top, n)
    ]


def choose(start, options):
    keep = [{"indices": [], "score": start}] + [
        x for x in options if not any(p.losses(start, x["score"]))
    ]

    def score(x):
        return p.metrics(x["score"])[0]

    selected = min(keep, key=score)
    size = len(selected["indices"])
    same = [x for x in options if len(x["indices"]) == size] if size else options
    return selected, min(same, key=score)


def search(moves, measure):
    start = measure([])
    options = []

    def evaluate(idx):
        v = measure(idx)
        options.append({"indices": idx, "score": v})
        if len(options) % 5 == 0:
            print("Physical trials", len(options), flush=True)

    for i in range(len(moves)):
        evaluate([i])
    for idx in combinations(start, [v["score"] for v in options]):
        evaluate(idx)
    return {"initial": start, "options": options}


def replay(data, moves):
    n = len(moves)
    options = data["options"]
    ids = [[i] for i in range(n)] + combinations(
        data["initial"], [v["score"] for v in options[:n]]
    )
    if [v["indices"] for v in options] != ids:
        raise ValueError("Changed trials")
    return choose(data["initial"], options)


def verify(teacher, doc, cfg, arms):
    data = doc["data"]
    if doc["config"] != cfg or doc["digest"] != digest(data):
        raise ValueError("Changed selection")
    selected = replay(data, cfg["moves"])
    results = data["results"]
    original = f.keys(WIDTH, teacher)[0]
    expected = {BASE, original, *keys(teacher)}
    if set(results) != expected or results[BASE]["physical"][0] != data["initial"]:
        raise ValueError("Missing reference")
    for k in (BASE, original):
        item = results[k]
        if any(item[field] != arms[k][field] for field in ("drop", "sha256")) or [
            r["actions"] for r in item["physical"]
        ] != [r["actions"] for r in arms[k]["physical"]]:
            raise ValueError("Changed prior command scores")
    for k, trial in zip(keys(teacher), selected, strict=True):
        item = results[k]
        drops = plan(arms[BASE]["drop"], cfg["moves"], trial["indices"])
        if item["drop"] != drops or item["physical"][0] != trial["score"]:
            raise ValueError("Wrong selection")
        manifest = {
            **t.spec(WIDTH),
            "format": k,
            "sha256": item["sha256"],
            "plan": digest([{k: {"drop": v}} for v in drops]),
        }
        if (
            t.path(k).stat().st_size != cfg["bytes"]
            or read(t.path(k).with_suffix(".json")) != manifest
        ):
            raise ValueError("Wrong packed model")
    for x, y in itertools.combinations(results.values(), 2):
        if (x["drop"] == y["drop"]) != (x["sha256"] == y["sha256"]):
            raise ValueError("Unexpected physical identity")
    for r in results.values():
        if len(r["physical"]) != 2:
            raise ValueError("Missing check")
        for v in r["physical"]:
            p.metrics(v)
    return results


def checked(k):
    teacher = teacher_for(t.role(k)[1])
    cfg, arms = inputs(teacher)
    return {**cfg, **verify(teacher, read(marker(teacher)), cfg, arms)[k]}


def run(teacher):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, arms = inputs(teacher)
    original = f.keys(WIDTH, teacher)[0]
    base = arms[BASE]["drop"]
    moves = cfg["moves"]

    def sources():
        for key in (BASE, original):
            if checksum(t.path(key)) != arms[key]["sha256"]:
                raise ValueError("Changed inputs")
        if checksum(t.b.o.path(t.b.SOURCE)) != cfg["parent"]:
            raise ValueError("Changed parent")

    sources()
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        folds = p.prepare(engine)
        layers = t.core.layers_of(engine)
        prior = p.measure(engine, folds[0])
        with t.rollback(engine) as weights:
            active = [None] * len(layers)

            def install(drops):
                for i, (layer, w, d) in enumerate(
                    zip(layers, weights, drops, strict=True)
                ):
                    if active[i] != d:
                        t.core.assign(layer, t.gather(w, d, t.b.BLOCK))
                        active[i] = d

            def evaluate(idx):
                install(plan(base, moves, idx))
                return p.measure(engine, folds[0])

            data = search(moves, evaluate)
            chosen = replay(data, moves)
            data["results"] = {}
            for k in (BASE, original):
                install(arms[k]["drop"])
                scores = [p.measure(engine, fold) for fold in folds]
                if [r["actions"] for r in scores] != [
                    r["actions"] for r in arms[k]["physical"]
                ]:
                    raise ValueError("Wrong reconstruction")
                data["results"][k] = {
                    "drop": arms[k]["drop"],
                    "physical": scores,
                    "sha256": arms[k]["sha256"],
                }
            for k, trial in zip(keys(teacher), chosen, strict=True):
                drops = plan(base, moves, trial["indices"])
                install(drops)
                scores = [p.measure(engine, fold) for fold in folds]
                if scores[0] != trial["score"]:
                    raise ValueError("Irreproducible selection")
                sha = t.save_reload(engine, gg, k, drops)
                if scores != [p.measure(engine, fold) for fold in folds]:
                    raise ValueError("Reload changed decisions")
                data["results"][k] = {"drop": drops, "physical": scores, "sha256": sha}
                print(
                    k, trial["indices"], [p.metrics(v)[0] for v in scores], flush=True
                )
        if p.measure(engine, folds[0]) != prior:
            raise ValueError("Failed rollback")
    sources()
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(teacher, doc, *inputs(teacher))
    write(marker(teacher), doc)


def job(teacher):
    from campaign import Work

    return Work(
        "preserve-" + teacher,
        marker(teacher),
        ("./torch-run", "preserve_search.py", teacher),
        (f.marker(WIDTH, teacher),),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("guide", choices=ARMS)
    run(cli.parse_args().guide)
