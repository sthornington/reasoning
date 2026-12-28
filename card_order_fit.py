"""Use counterfactual card order to choose where to transfer verified teacher actions."""

import argparse
import math
import random
from statistics import mean

import binding_routes as parcels
import lift_repair as r
import transfer_trial as t
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

l, p, s, e = r.base, r.p, r.s, r.e
h = p.h
ROOT = r.ROOT / "orders"
MODELS = {"intact": l.RECIPIENT, "cut": l.DONOR}
TITLES = {
    "mapped": "both orders",
    "tail": "last only",
    "random": "both orders at random sites",
}
FITS = {
    f"order-{kind}-{arm}": f"{kind.title()}, {label}"
    for kind in MODELS
    for arm, label in TITLES.items()
}
RETURNED = {
    f"return-{arm}": f"Refit then cut, {label}" for arm, label in TITLES.items()
}
PROTECTED = {
    "preserve-intact-work": "Intact, protect work",
    "preserve-intact-start": "Intact, protect starts",
    "preserve-intact-replay": "Intact, replay update",
}
DELTA = {
    "delta-intact-full": "Intact, work difference",
    "delta-intact-half": "Intact, half difference",
    "delta-intact-reverse": "Intact, reversed difference",
}
ORIENT = {
    "work-intact-scale": "Intact, scaled down",
    "work-intact-rotate": "Intact, rotated change",
    "work-cut-full": "Cut, work difference",
    "work-cut-scale": "Cut, scaled down",
    "work-cut-rotate": "Cut, rotated change",
}
MASKS = {
    "mask-intact-parent": "Intact, masked tool update",
    "mask-intact-full": "Intact, masked repair",
}
LOCAL = {
    "local-cut-full": "Cut, locally fitted repair",
    "local-cut-scale": "Cut, locally scaled",
    "local-cut-rotate": "Cut, locally rotated",
}
RESTORE = {
    f"rank-{width}-{route}{suffix}": f"{description}, {label}"
    for width, route, description in (
        ("cut", "local", "Local 2.69B"),
        ("cut", "copy", "Transferred 2.69B"),
        ("intact", "wide", "Original 3.22B"),
    )
    for suffix, label in (("", "rank sites"), ("-control", "size control"))
}
REFLECT = {
    f"swap-{kind}-{arm}": f"{kind.title()}, {label}"
    for kind in MODELS
    for arm, label in (
        ("pad", "padded adapter"),
        ("full", "learned swap"),
        ("half", "half swap"),
        ("reverse", "reverse swap"),
    )
}
CONTROLS = {
    f"check-{kind}-{arm}": f"{kind.title()}, {label}"
    for kind in MODELS
    for arm, label in (
        ("random", "swap at random sites"),
        ("scramble", "shifted swap targets"),
        ("short", "swap reduced to rank eight"),
        ("baseline", "parent refactored at rank eight"),
    )
}
PAIRS = {
    f"pair-{kind}-{key}": f"{kind.title()}, {title}"
    for kind in MODELS
    for key, title in (
        ("packed", "swap without padding"),
        ("donors", "six rank cuts"),
        ("chosen", "two layers together"),
        ("other", "complementary pair"),
    )
}
ACTION = {
    f"action-{kind}-{arm}": f"{kind.title()}, {label}"
    for kind in MODELS
    for arm, label in (
        ("fit", "action fit"),
        ("random", "random action sites"),
        ("reverse", "reversed action fit"),
    )
}
REASONED = {
    f"reasoned-{kind}-{arm}": f"{kind.title()}, {label}"
    for kind in MODELS
    for arm, label in (
        ("fit", "work-conditioned fit"),
        ("random", "random work sites"),
        ("reverse", "reversed work fit"),
    )
}
RECOVERY = {
    f"recover-{kind}-{arm}": f"{kind.title()}, {label}"
    for kind in MODELS
    for arm, label in (
        ("work", "teacher after work"),
        ("empty", "teacher after empty field"),
        ("reverse", "teacher after reversed work"),
        ("random", "teacher at random sites"),
    )
}
FILTERED = {
    f"filter-{kind}-{arm}": f"{kind.title()}, {label}"
    for kind in MODELS
    for arm, label in (
        ("read", "protect verdicts"),
        ("request", "protect requests"),
        ("mixed", "protect mixed actions"),
        ("scale", "match edit norm"),
    )
}
REFIT = {
    f"refit-{kind}-{arm}": f"{kind.title()}, {label}"
    for kind in MODELS
    for arm, label in (
        ("request", "restore request responses"),
        ("average", "restore average response"),
        ("reverse", "reverse request correction"),
    )
}
STREAM = {
    "stream-cut-change": "Cut, paired change",
    "stream-cut-common": "Cut, pair average",
    "stream-cut-both": "Cut, full residual",
}
BALANCE = {
    "contrast-cut-weighted": "Cut, weighted contrasts",
    "contrast-cut-rotated": "Cut, rotated contrasts",
}
FILES = {
    **parcels.ARMS,
    **BALANCE,
    **STREAM,
    **REFIT,
    **FILTERED,
    **RECOVERY,
    **REASONED,
    **ACTION,
    **FITS,
    **RETURNED,
    **PROTECTED,
    **DELTA,
    **ORIENT,
    **MASKS,
    **LOCAL,
    **RESTORE,
    **REFLECT,
    **CONTROLS,
    **PAIRS,
}
DELTA_RECEIPT = ROOT / "delta" / "complete.json"
PROTECT_RECEIPT = ROOT / "protect" / "complete.json"
PRIMARY = tuple(k for k in FITS if k.endswith("-mapped"))
RETURN_RECEIPT = ROOT / "returned" / "complete.json"
SEED = 872093
LAYOUTS = ("training", "changed", "reverse")


def marker(kind):
    if kind not in MODELS:
        raise ValueError("Unknown width")
    return ROOT / kind / "complete.json"


def family(k):
    if k in RETURNED:
        return "cut"
    if k not in FILES:
        raise ValueError("Unknown order edit")
    return k.split("-")[1]


def path(k):
    return receipt(k).with_name(k + ".gguf")


def receipt(k):
    if k in parcels.ARMS:
        import parcel_fit

        return parcel_fit.DONE
    if k in BALANCE:
        import stream_balance

        return stream_balance.marker(False)
    if k in STREAM:
        import paired_stream

        return paired_stream.DONE
    if k in REFIT:
        import action_refit

        return action_refit.marker(family(k))
    if k in FILTERED:
        import action_filter

        return action_filter.marker(family(k))
    if k in RECOVERY:
        import action_recovery

        return action_recovery.marker(family(k))
    if k in REASONED:
        import reasoned_action

        return reasoned_action.marker(family(k))
    if k in ACTION:
        import action_bridge

        return action_bridge.marker(family(k))
    if k in PAIRS:
        import order_pair

        return order_pair.marker(family(k))
    if k in CONTROLS:
        import order_control

        return order_control.marker(family(k))
    if k in REFLECT:
        import order_reflect

        return order_reflect.marker(family(k))
    if k in RESTORE:
        import rank_restore

        return rank_restore.marker(rank_restore.route(k))
    if k in LOCAL:
        import work_relearn

        return work_relearn.DONE
    if k in MASKS:
        import work_mask

        return work_mask.DONE
    if k in ORIENT:
        import work_orientation

        return work_orientation.DONE
    if k in DELTA:
        return DELTA_RECEIPT
    if k in PROTECTED:
        return PROTECT_RECEIPT
    return RETURN_RECEIPT if k in RETURNED else marker(family(k))


def model(k):
    return l.MODEL if family(k) == "intact" else l.cut.path(l.DONOR)


def arms(kind):
    marker(kind)
    return [k for k in FITS if family(k) == kind]


def lessons():
    cat = read(e.SNAPSHOT)
    scores = e.verify("teacher", "deliberating")
    records = read(e.marker("teacher", "deliberating"))["rows"]
    names = list(e.task.TOPICS)
    out = []
    for q, rec, ok in zip(e.questions(), records, scores, strict=True):
        if q["need"] != "both":
            continue
        if not ok["minimal"] or rec["uid"] != q["uid"]:
            raise ValueError("Incomplete teacher demonstration")
        f, w, a = rec["actions"]
        name, month = q["name"], q["month"]
        if (
            f[:2] != ["facts", name]
            or w[:2] != ["web", month]
            or a[0] != "answer"
            or a[1].split()
            != [e.target(q, cat), str(q["card"]), str(cat[month]["magnitude"])]
        ):
            raise ValueError("Unverified demonstration")
        i = names.index(name)
        distractors = [names[(i + n) % len(names)] for n in (1, 5)]
        wrong = next(
            e.task.MONTHS[n]
            for n in names[i + 1 :] + names[:i]
            if (cat[e.task.MONTHS[n]]["magnitude"] >= 7.0)
            != (cat[month]["magnitude"] >= 7.0)
        )
        out.append((q, distractors, wrong, ("FACT " + name, "WEB " + month, a[1])))
    if len(out) != 24 or len({(q["name"], q["above"]) for q, *_ in out}) != 24:
        raise ValueError("Missing training comparisons")
    return out


def rows(example, cat, tail=False):
    q, others, wrong, commands = example
    name, month = q["name"], q["month"]
    hit, web = ("facts", name), ("web", month)
    front = [*reversed(others), name] if tail else [name, *others]
    result = []

    def add(cards, seen, history, label):
        content = [
            q["q"],
            *[e.source_text(cat, "facts", k) for k in cards],
            e.source_text(cat, "web", seen),
        ]
        prompt = e.prompt({**q, "q": "\n".join(content), "need": "both"}, history, cat)
        result.append({"system": prompt[0], "user": prompt[1], "gold": commands[label]})

    add(front, month, [], 2)
    add([*others, name], month, [], 2)
    add(others, month, [], 0)
    add(others, month, [hit], 2)
    add(front, wrong, [], 1)
    add(others, wrong, [], 0)
    add(others, wrong, [hit], 1)
    add(others, wrong, [hit, web], 2)
    return result


def training(tail=False):
    cat = read(e.SNAPSHOT)
    examples = [rows(q, cat, tail) for q in lessons()]
    rng = random.Random(SEED)
    groups = []
    # Each step contains one example per action context, and each
    # question occurs once in each context over all 24 steps.
    for context in zip(*examples, strict=True):
        col = list(context)
        rng.shuffle(col)
        groups.append(col)
    steps = [list(group) for group in zip(*groups, strict=True)]
    if len(steps) != p.STEPS or len({x["user"] for step in steps for x in step}) != 192:
        raise ValueError("Incorrect action count")
    return steps


def panel(layout):
    if layout not in LAYOUTS:
        raise ValueError("Unknown panel")
    out = []
    if layout == "training":
        cat = read(e.SNAPSHOT)
        for ex in lessons():
            q = ex[0]
            if q["above"] == (list(e.task.TOPICS).index(q["name"]) % 2 == 0):
                out.extend((x["system"], x["user"]) for x in rows(ex, cat)[:2])
    else:
        if set(e.task.TOPICS) & set(t.book.TOPICS):
            raise ValueError("Overlap between catalogs")
        cat = read(t.x.h.SNAPSHOT)
        cases = {(q["name"], q["above"]): q for q in t.panel() if q["need"] == "read"}
        for i, name in enumerate(t.book.TOPICS):
            q = cases[name, (i % 2 == 0) ^ (layout == "reverse")]
            out.append(t.render(q, [], cat))
            last = {**q, "need": "both", "others": [*q["others"], q["name"]]}
            out.append(t.render(last, [], cat))
    if len(out) != 24 or len(set(out)) != 24:
        raise ValueError("Wrong order contrasts")
    return out


def config(kind):
    marker(kind)
    info = l.config()
    intact = kind == "intact"
    return {
        "version": 1,
        "kind": kind,
        "base": info["model" if intact else "donor"],
        "parent": l.checked()[r.LIFT]["sha256"] if intact else info["adapters"][r.CUT],
        "width": l.WIDTH if intact else l.cut.WIDTH,
        "bytes": info["base_bytes"] - (0 if intact else l.cut.BYTES),
        "batches": [digest(training(x)) for x in (False, True)],
        "seed": SEED,
        "panel": digest([panel(x) for x in LAYOUTS]),
        "guards": digest(p.guards()),
        "lr": p.LR,
        "steps": p.STEPS,
        "actions": digest(lessons()),
    }


def gaps(logits, answers):
    if len(logits) != 24 or set(answers) & set(h.WEB):
        raise ValueError("Invalid logit comparison")
    margin = logits[:, answers].logsumexp(1) - logits[:, list(h.WEB)].logsumexp(1)
    return (margin[1::2] - margin[::2]).tolist()


def scan(engine, batches, answers):
    def one(batch, ids=()):
        with h.exchange(engine, ids, batch[1]):
            return gaps(s.n.base.s.last(engine, batch), answers)

    raw = one(batches["training"])
    effects = [
        mean(x - y for x, y in zip(raw, one(batches["training"], [i]), strict=True))
        for i in range(h.m.N)
    ]
    sites = h.choose(effects)
    stats = {}
    for name, batch in batches.items():
        stats[name] = {
            "base": one(batch),
            **{k: one(batch, v) for k, v in sites.items()},
        }
    return {"single": effects, "sites": sites, "gaps": stats}


def run(kind):
    import torch

    cfg = config(kind)
    marker(kind).parent.mkdir(parents=True, exist_ok=True)
    source = l.path(r.LIFT) if kind == "intact" else p.path(r.CUT)
    torch.manual_seed(SEED)
    with s.card_focus.deployed(MODELS[kind]) as (engine, g), torch.no_grad():
        if checksum(model(arms(kind)[0])) != cfg["base"]:
            raise ValueError("Wrong base")
        parent = r.b.load_adapter(g, source, cfg["parent"], cfg["width"])
        batches = {name: h.c.batch(engine.tok, panel(name)) for name in LAYOUTS}
        answers = sorted(
            {
                engine.tok.encode(v, add_special_tokens=False)[0]
                for v in (" YES", " NO", "YES", "NO")
            }
        )

        def start():
            return s.n.base.s.last(engine, batches["training"])

        initial = start()
        with s.d.install(engine, parent):
            before = start()
            data = scan(engine, batches, answers)
            print(kind, data["sites"], flush=True)
            indices = sorted(
                set(data["sites"]["strong"]) | set(data["sites"]["random"])
            )
            guards = p.capture(engine, p.encode(engine.tok, p.guards()), indices)
            if not torch.equal(before, start()):
                raise ValueError("Scan rollback failed")
        data["edits"] = {}
        for k in arms(kind):
            torch.manual_seed(SEED)
            sites = data["sites"]["random" if k.endswith("-random") else "strong"]
            anchors = {i: guards[i] for i in sites}
            settings = {"layers": sites, "protected": True}
            examples = [
                [s.n.transfer.encode(engine.tok, z) for z in step]
                for step in training(k.endswith("-tail"))
            ]
            print(k, sites, flush=True)
            result, losses, ranks = p.update(
                engine, parent, settings, examples, anchors
            )
            for i, ((x, y), (u, v)) in enumerate(zip(parent, result, strict=True)):
                if not torch.equal(y, v) or (torch.equal(x, u) == (i in sites)):
                    raise ValueError("Changed the wrong factors")
            with s.d.install(engine, result):
                active = {
                    name: s.n.base.s.last(engine, batch)
                    for name, batch in batches.items()
                }
            fresh = s.d.export(g, path(k), result)
            with s.d.install(engine, fresh):
                for name, batch in batches.items():
                    if not torch.equal(active[name], s.n.base.s.last(engine, batch)):
                        raise ValueError("Reload changed predictions")
            if not torch.equal(initial, start()):
                raise ValueError("Changed unadapted model")
            with s.d.install(engine, parent):
                if not torch.equal(before, start()):
                    raise ValueError("Adapter rollback failed")
            data["edits"][k] = {
                "sha256": checksum(path(k)),
                "bytes": path(k).stat().st_size,
                "layers": sites,
                "loss": losses,
                "drift": p.drift(fresh, parent, anchors),
                "ranks": list(ranks.values()),
                "gaps": {n: gaps(z, answers) for n, z in active.items()},
            }
            print(k, mean(losses[-6:]), flush=True)
    if cfg != config(kind):
        raise ValueError("Training inputs changed")
    validate(kind, data)
    write(marker(kind), {"config": cfg, "data": data, "digest": digest(data)})
    checked(kind)


def validate(kind, data):
    effects = data["single"]
    if (
        len(effects) != h.m.N
        or not all(map(math.isfinite, effects))
        or data["sites"] != h.choose(effects)
    ):
        raise ValueError("Invalid layer ranking")
    if set(data["gaps"]) != set(LAYOUTS):
        raise ValueError("Missing contrast")

    def check(x):
        if len(x) != 12 or not all(map(math.isfinite, x)):
            raise ValueError("Missing exhibit")

    for variants in data["gaps"].values():
        if set(variants) != {"base", "random", "quiet", "strong"}:
            raise ValueError("Missing exchange")
        for x in variants.values():
            check(x)
    records = data["edits"]
    if (
        set(records) != set(arms(kind))
        or len({v["sha256"] for v in records.values()}) != 3
    ):
        raise ValueError("Incomplete controls")
    for k, v in records.items():
        parent = l.path(r.LIFT) if kind == "intact" else p.path(r.CUT)
        if (
            v["sha256"] != checksum(path(k))
            or v["bytes"] != parent.stat().st_size
            or v["bytes"] != path(k).stat().st_size
            or v["layers"]
            != data["sites"]["random" if k.endswith("-random") else "strong"]
            or len(v["ranks"]) != 4
            or not all(0 < rank <= 256 for rank in v["ranks"])
            or len(v["drift"]) != 4
            or not all(0 <= value < 1e3 for value in v["drift"])
            or len(v["loss"]) != p.STEPS
            or not all(0 <= value < 1e4 for value in v["loss"])
            or set(v["gaps"]) != set(LAYOUTS)
        ):
            raise ValueError("Unverified refit")
        for x in v["gaps"].values():
            check(x)


def checked(kind):
    doc = read(marker(kind))
    if doc["config"] != config(kind) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Wrong order experiment")
    validate(kind, doc["data"])
    return doc["data"]


def info(k):
    if k in parcels.ARMS:
        import parcel_fit

        return parcel_fit.checked()["edits"][k]
    if k in BALANCE:
        import stream_balance

        return stream_balance.checked(False)["edits"][k]
    if k in STREAM:
        import paired_stream

        return paired_stream.checked()["edits"][k]
    if k in REFIT:
        import action_refit

        return action_refit.checked(family(k))["edits"][k]
    if k in FILTERED:
        import action_filter

        return action_filter.checked(family(k))["edits"][k]
    if k in RECOVERY:
        import action_recovery

        return action_recovery.checked(family(k))["edits"][k]
    if k in REASONED:
        import reasoned_action

        return reasoned_action.checked(family(k))["edits"][k]
    if k in ACTION:
        import action_bridge

        return action_bridge.checked(family(k))["edits"][k]
    if k in PAIRS:
        import order_pair

        return order_pair.checked(family(k))["edits"][k]
    if k in CONTROLS:
        import order_control

        return order_control.checked(family(k))["edits"][k]
    if k in REFLECT:
        import order_reflect

        return order_reflect.checked(family(k))["edits"][k]
    if k in RESTORE:
        import rank_restore

        return rank_restore.checked(rank_restore.route(k))["edits"][k]
    if k in LOCAL:
        import work_relearn

        return work_relearn.checked()["edits"][k]
    if k in MASKS:
        import work_mask

        return work_mask.checked()[k]
    if k in ORIENT:
        import work_orientation

        return work_orientation.checked()["edits"][k]
    if k in DELTA:
        import work_delta

        return work_delta.checked()[k]
    if k in PROTECTED:
        import work_preserve

        return work_preserve.checked()["edits"][k]
    if k in RETURNED:
        import card_order_cut

        return card_order_cut.checked()[k]
    return checked(family(k))["edits"][k]


def job(kind):
    from campaign import Work

    return Work(
        "fit-orders-" + kind,
        marker(kind),
        ("./torch-run", "card_order_fit.py", kind),
        (l.DONE, e.marker("teacher", "deliberating"), t.x.h.SNAPSHOT),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=MODELS)
    run(parser.parse_args().kind)
