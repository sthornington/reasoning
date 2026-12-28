"""Find the contribution of a card match to choosing the first tool."""

import math
import random
from contextlib import contextmanager, nullcontext
from statistics import mean
from types import SimpleNamespace

import state_sites as sites
from inquiry import write
from skills_probe import digest
from width_study import read

c, m = sites.c, sites.m
s, x = m.s, m.x
e = x.e
ROOT = m.ROOT / "gate"
DONE = ROOT / "map.json"
SEED = 627413
COUNT = 4
PARENT = "site-shift"
PANELS = ("original", "changed", "fresh first", "fresh last")
FACT, WEB = s.card_focus.FACT, s.card_focus.WEB
FRESH = [
    "Badger",
    "Manatee",
    "Cricket",
    "Egret",
    "Zebra",
    "Harp",
    "Kestrel",
    "Otter",
    "Pelican",
    "Meerkat",
    "Tundra",
    "Walrus",
]


def fresh_book():
    if set(FRESH) & (
        set(e.task.TOPICS)
        | set(x.h.cards.TOPICS)
        | set(c.trial.book.TOPICS)
        | set(c.trial.r.WORDS)
    ):
        raise ValueError("Repeated exhibit alias")
    months = list(x.h.cards.MONTHS.values())
    random.Random(SEED).shuffle(months)
    by_name = dict(zip(FRESH, months, strict=True))
    return SimpleNamespace(
        TOPICS=FRESH,
        MONTHS=by_name,
        CARDS=[
            f"{k} exhibit. Sample month {v}. Catalog card {720 + 3 * i}."
            for i, (k, v) in enumerate(by_name.items())
        ],
    )


def prompts(panel, empty=False):
    if panel not in PANELS:
        raise ValueError("Unrecognized panel")
    j = PANELS.index(panel)
    directory = (e.task, x.h.cards, fresh_book(), fresh_book())[j]
    names = list(directory.TOPICS)
    random.Random(SEED + min(j, 2)).shuffle(names)
    rows = []
    for i in range(0, 12, 2):
        op = "at least" if i % 4 == 0 else "less than"
        for name in names[i : i + 2]:
            question = (
                f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} 7.0?"
                if j == 0
                else f"For the {name} exhibit, was the maximum global earthquake magnitude {op} 7.1 in the sample month?"
                if j == 1
                else f"During the month linked to exhibit {name}, was the world's highest earthquake magnitude {op} 7.3?"
            )
            for card in [None] if empty else names[i : i + 2]:
                cards = [] if empty else [card, names[(i + 3) % 12]]
                if j % 2:
                    cards.reverse()
                rows.append(render(directory, name, question, cards))
    if len(set(rows)) != len(rows):
        raise ValueError("Repeated question")
    return rows


def render(directory, name, question, cards):
    if len(set(cards)) != len(cards):
        raise ValueError("Repeated card")
    extra = [e.source_text({}, "facts", k, directory) for k in cards]
    q = {
        "q": "\n".join([question, *extra]),
        "name": name,
        "month": directory.MONTHS[name],
        "need": "both",
    }
    return e.prompt(q, [], {}, directory)


def config():
    meta = sites.checked()
    if meta["config"]["layers"]["site-shift"] != 0:
        raise ValueError("Different starting point")
    return {
        "version": 1,
        "source": meta["edits"][PARENT]["sha256"],
        "base": s.n.b.checked(s.n.SOURCE)["sha256"],
        "tokens": [list(FACT), list(WEB)],
        "panels": digest([prompts(p, k) for p in PANELS for k in (False, True)]),
        "count": COUNT,
        "seed": SEED,
    }


def donor(g):
    a, b = [m.bridge.donor(g, k) for k in s.NATIVE]
    return sites.combine(a, b, [0])


def measure(logits, empty=False):
    import torch

    if len(logits) != (12 if empty else 24):
        raise ValueError("Unbalanced input")
    top = logits.argmax(1)
    want = top.new_tensor(
        ([True] * 12 if empty else [False, True, True, False] * 6), dtype=torch.bool
    )
    fact = torch.isin(top, top.new_tensor(FACT))
    web = torch.isin(top, top.new_tensor(WEB))
    right = torch.where(want, fact, web)
    margin = logits[:, FACT].logsumexp(1) - logits[:, WEB].logsumexp(1)
    margin = torch.where(want, margin, -margin)
    return {
        "margins": margin.view(6, -1).mean(1).tolist(),
        "fact": int((want & fact).sum()),
        "web": int((~want & web).sum()),
        "groups": int(right.view(6, -1).all(1).sum()),
    }


def delta(before, after):
    return [u - v for u, v in zip(before["margins"], after["margins"], strict=True)]


def choose(values, *, depth=m.N):
    if depth < COUNT or len(values) != depth or not all(map(math.isfinite, values)):
        raise ValueError("Incomplete map")
    return {
        "strong": sorted(
            sorted(range(depth), key=values.__getitem__, reverse=True)[:COUNT]
        ),
        "quiet": sorted(sorted(range(depth), key=lambda i: abs(values[i]))[:COUNT]),
        "random": sorted(random.Random(SEED).sample(range(depth), COUNT)),
    }


@contextmanager
def exchange(engine, indices, ends):
    import torch

    handles = []
    layers = s.n.base.core.layers_of(engine)
    if (
        len(ends) != 24
        or len(set(indices)) != len(indices)
        or not set(indices) <= set(range(len(layers)))
    ):
        raise ValueError("Invalid intervention")
    rows = torch.arange(len(ends), device=ends.device)

    def replace(module, args):
        x = args[0]
        y = x.clone()
        y[rows, ends] = x[rows, ends][rows ^ 1]
        return (y, *args[1:])

    try:
        for i in indices:
            handles.append(layers[i].mlp.down_proj.register_forward_pre_hook(replace))
        yield
    finally:
        for h in handles:
            h.remove()


def validate(data, fixed=None):
    panels = data["panels"]
    first = panels["original"]["base"]
    if set(panels) != set(PANELS) or data["sites"] != (
        choose([mean(delta(first, a)) for a in data["single"]]) | (fixed or {})
    ):
        raise ValueError("Map or selection changed")
    for p in panels.values():
        if set(p) != {"empty", "base", *data["sites"]}:
            raise ValueError("Missing control")
        for k, v in p.items():
            if (
                len(v["margins"]) != 6
                or not all(map(math.isfinite, v["margins"]))
                or not 0 <= v["groups"] <= 6
                or not 0 <= v["fact"] <= 12
                or not 0 <= v["web"] <= (0 if k == "empty" else 12)
            ):
                raise ValueError("Invalid first action")


def checked():
    v = read(DONE)
    if config() != v["config"] or v["digest"] != digest(v["data"]):
        raise ValueError("Changed map")
    validate(v["data"])
    return v["data"]


def scan(engine, params, fixed=None):
    """Select on the first panel only. Test locked sites without re-ranking."""
    import torch

    first = c.batch(engine.tok, prompts("original"))

    def logits(batch):
        return x.base.s.last(engine, batch)

    raw = logits(first)
    data = {"panels": {}}
    with s.d.install(engine, params) if params is not None else nullcontext():
        for name in PANELS:
            batch = first if name == "original" else c.batch(engine.tok, prompts(name))
            base = logits(batch)
            panel = {
                "base": measure(base),
                "empty": measure(
                    logits(c.batch(engine.tok, prompts(name, True))), True
                ),
            }

            def swap(indices, batch=batch):
                with exchange(engine, indices, batch[1]):
                    return measure(logits(batch))

            if name == "original":
                data["single"] = [swap([i]) for i in range(m.N)]
                data["sites"] = choose(
                    [mean(delta(panel["base"], a)) for a in data["single"]]
                )
                data["sites"].update(fixed or {})
                print("Selected", data["sites"], flush=True)
            for k, indices in data["sites"].items():
                panel[k] = swap(indices)
            if not torch.equal(base, logits(batch)):
                raise ValueError("Swap rollback failed")
            data["panels"][name] = panel
            print(name, panel["base"], flush=True)
    if not torch.equal(raw, logits(first)):
        raise ValueError("Adapter rollback failed")
    return data


def run():
    import torch

    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    with s.card_focus.deployed(s.n.SOURCE) as (engine, g), torch.no_grad():
        data = scan(engine, donor(g))
    validate(data)
    if cfg != config():
        raise ValueError("Input drift")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})


def job():
    from campaign import Work

    return Work("state-gate-map", DONE, ("./torch-run", "state_gate.py"), (sites.DONE,))


if __name__ == "__main__":
    run()
