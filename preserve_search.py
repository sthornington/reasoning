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


def keys(teacher, width=WIDTH):
    return [f"track-{width}-{tag}" for tag in ARMS[teacher]]


def teacher_for(tag):
    return next(g for g, tags in ARMS.items() if tag in tags)


def marker(teacher, width=WIDTH):
    if teacher not in ARMS or width not in t.WIDTHS:
        raise ValueError("Unknown guide")
    prefix = "preserve-" if width == WIDTH else f"preserve-{width}-"
    return t.ROOT / (prefix + teacher + ".json")


def inputs(teacher, width=WIDTH):
    source_key = f.z.w.pg.base(width)
    full = f.keys(width, teacher)[0]
    source = f.marker(width, teacher)
    previous = read(source)
    arms = f.verify(width, teacher, previous, f.config(width, teacher))
    moves = u.changes(arms[source_key]["drop"], arms[full]["drop"])
    cfg = {
        **t.spec(width),
        "guard": 1,
        "guide": teacher,
        "keys": keys(teacher, width),
        "previous": previous["digest"],
        "local": arms[source_key]["sha256"],
        "edited": arms[full]["sha256"],
        "moves": moves,
        "fit": digest(p.questions()),
        "examples": p.TOKENS,
        "pool": POOL,
        "batch": f.z.BATCH,
    }
    if (
        plan(arms[source_key]["drop"], moves, list(range(len(moves))))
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
    return selected, min(same, key=score, default=selected)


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


def verify(teacher, doc, cfg, arms, width=WIDTH):
    source_key = f.z.w.pg.base(width)
    data = doc["data"]
    if doc["config"] != cfg or doc["digest"] != digest(data):
        raise ValueError("Changed selection")
    selected = replay(data, cfg["moves"])
    results = data["results"]
    original = f.keys(width, teacher)[0]
    expected = {source_key, original, *keys(teacher, width)}
    if (
        set(results) != expected
        or results[source_key]["physical"][0] != data["initial"]
    ):
        raise ValueError("Missing reference")
    for k in (source_key, original):
        item = results[k]
        if any(item[field] != arms[k][field] for field in ("drop", "sha256")) or [
            r["actions"] for r in item["physical"]
        ] != [r["actions"] for r in arms[k]["physical"]]:
            raise ValueError("Changed prior command scores")
    for k, trial in zip(keys(teacher, width), selected, strict=True):
        item = results[k]
        drops = plan(arms[source_key]["drop"], cfg["moves"], trial["indices"])
        if item["drop"] != drops or item["physical"][0] != trial["score"]:
            raise ValueError("Wrong selection")
        manifest = {
            **t.spec(width),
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
    width, tag = t.role(k)
    teacher = teacher_for(tag)
    cfg, arms = inputs(teacher, width)
    return {**cfg, **verify(teacher, read(marker(teacher, width)), cfg, arms, width)[k]}


def run(teacher, width=WIDTH):
    import torch

    import card_focus

    source_key = f.z.w.pg.base(width)
    torch.set_num_threads(2)
    cfg, arms = inputs(teacher, width)
    original = f.keys(width, teacher)[0]
    base = arms[source_key]["drop"]
    moves = cfg["moves"]

    def sources():
        for key in (source_key, original):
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
            for k in (source_key, original):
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
            for k, trial in zip(keys(teacher, width), chosen, strict=True):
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
    verify(teacher, doc, *inputs(teacher, width), width)
    write(marker(teacher, width), doc)


def job(teacher, width=WIDTH):
    from campaign import Work

    return Work(
        marker(teacher, width).stem,
        marker(teacher, width),
        ("./torch-run", "preserve_search.py", teacher, str(width)),
        (f.marker(width, teacher),),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("guide", choices=ARMS)
    cli.add_argument("width", choices=t.WIDTHS, type=int, nargs="?", default=WIDTH)
    args = cli.parse_args()
    run(args.guide, args.width)
