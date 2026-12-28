"""Causal effects of normalization scales on identifying the subject of a card."""

import math
import random
from contextlib import contextmanager

import norm_transfer as n
from binding_portable import checksum
from host_snapshot import fingerprint, host_snapshot
from inquiry import write
from skills_probe import digest
from width_study import read

base, h, e = n.base, n.h, n.e
SOURCE = "gain-before"
ROOT = n.ROOT / "card-focus"
DONE = ROOT / "survey.json"
STEP = 0.025
SEED = 94751
PER_KIND = 3
FACT = (n.cmd.TOKEN, n.cmd.BARE)
WEB = base.s.WEB
SPLITS = ("discovery", "replication", "unrelated")
FILES = {"focus-top": "Selected step", "focus-random": "Random step"}


TRAINED = {
    "focus-fit-top": "Selected refit",
    "focus-fit-random": "Random refit",
    "focus-fit-all": "Full refit with distraction",
}
ALL = {**FILES, **TRAINED}


def pairs(split):
    if split not in SPLITS:
        raise ValueError("Unknown panel")
    discovery = split == "discovery"
    book = e.task if discovery else h.cards
    tasks = e.questions() if discovery else h.questions()
    names = list(book.TOPICS)
    random.Random(SEED + int(not discovery)).shuffle(names)
    tasks = {(q["name"], q["above"]): q for q in tasks if q["need"] == "both"}
    prompts = []
    for i in range(0, 12, 2):
        for a in range(2):
            q = tasks[names[i + a], (i % 4 == 0) == discovery]
            for b in range(2):
                j = (i + b + (2 if split == "unrelated" else 0)) % 12
                card = e.source_text({}, "facts", names[j], book)
                if (q["name"] == names[j]) != (a == b and split != "unrelated"):
                    raise ValueError("Unbalanced crossing")
                prompts.append(e.prompt({**q, "q": q["q"] + "\n" + card}, [], {}, book))
    if len(set(prompts)) != 24:
        raise ValueError("Duplicate comparison")
    return prompts


def spec():
    info = n.checked(SOURCE)
    groups = [pairs(s) for s in SPLITS]
    if len({q for group in groups for q in group}) != 72 or set(e.task.TOPICS) & set(
        h.cards.TOPICS
    ):
        raise ValueError("Overlapping cards")
    return {
        "parent": info["sha256"],
        "parameters": info["parameters"],
        "bytes": info["bytes"],
        "step": STEP,
        "seed": SEED,
        "per_kind": PER_KIND,
        "panel": digest(groups),
        "commands": [list(FACT), list(WEB)],
        "version": 1,
    }


@contextmanager
def deployed(key=SOURCE):
    """Reconstruct the actual small GGUF without padding back to a wide model."""
    import torch

    if key == "distilled-plain":
        source, key, width = n.b.o.t, "plain", n.b.f.PAD
    else:
        source = n.b.o if key == n.b.SOURCE else n.b if key in n.b.KEYS else n
        width = n.b.f.PAD if key == n.b.SOURCE else n.b.WIDTH
    info = source.checked(key)
    g = base.tensors.library()
    book = base.decode(g, source.path(key), info["sha256"])
    engine, fp = base.load_checked(n.b.o.t.SOURCE)
    if fp != info["source"]:
        raise ValueError("Wrong dense origin")
    engine.model.requires_grad_(False)
    params = dict(engine.model.named_parameters())
    names = base.tensors.native_names()
    if set(names) != set(book) or set(names.values()) != set(params):
        raise ValueError("Unexpected tensor inventory")
    native = host_snapshot(engine.model)
    initial = base.core.remember(engine)
    try:
        with torch.no_grad():
            blocks = []
            skip = set()
            for layer in range(n.b.f.N):
                keys = n.b.f.o.names(layer)
                skip.update(keys)
                values = tuple(base.tensors.decode(book[k], "cuda") for k in keys)
                shape = (width, n.b.f.HIDDEN)
                if tuple(x.shape for x in values) != (shape, shape, shape[::-1]):
                    raise ValueError("Wrong reduced width")
                blocks.append(values)
            for k, name in names.items():
                if k not in skip:
                    w = params[name]
                    w.copy_(base.tensors.decode(book[k], "cuda").reshape_as(w))
            base.core.restore(engine, blocks)
            small = fingerprint(engine.model)
        yield engine, g
        if fingerprint(engine.model) != small:
            raise ValueError("Compact rollback failed")
    finally:
        with torch.no_grad():
            base.core.restore(engine, initial)
            for k, p in engine.model.named_parameters():
                p.copy_(native[k])
        if (
            fingerprint(engine.model) != fp
            or checksum(source.path(key)) != info["sha256"]
        ):
            raise ValueError("Native rollback failed")


def inputs(tok):
    import torch

    for s, expected in (("FACT", FACT), ("WEB", WEB)):
        ids = tuple(
            tok.encode(prefix + s, add_special_tokens=False)[0] for prefix in (" ", "")
        )
        if ids != expected:
            raise ValueError((s, ids))
    result = {}
    for k in SPLITS:
        ids = e.pr.tokenize(tok, pairs(k))["direct"]
        size = max(map(len, ids))
        result[k] = (
            torch.tensor(
                [x + [tok.pad_token_id] * (size - len(x)) for x in ids], device="cuda"
            ),
            torch.tensor([len(x) - 1 for x in ids], device="cuda"),
        )
    return result


def interaction(x):
    # Row order AA, AB, BA, BB. Swap which subject is relevant for the same card.
    v = x.reshape(-1, 4)
    return ((v[:, 1] - v[:, 0]) + (v[:, 2] - v[:, 3])) / 2


def odds(x):
    return x[:, list(FACT)].logsumexp(-1) - x[:, list(WEB)].logsumexp(-1)


def summary(x, control=False):
    import torch

    w = odds(x)
    scores = interaction(w)
    best = x.argmax(1)
    fact = torch.isin(best, best.new_tensor(FACT))
    web = torch.isin(best, best.new_tensor(WEB))
    match = best.new_tensor([1, 0, 0, 1]).bool().repeat(len(best) // 4)
    right = fact if control else torch.where(match, web, fact)
    return {
        "contrast": float(scores.mean()),
        "groups": scores.detach().tolist(),
        "correct": int(right.sum()),
        "whole": int(right.view(-1, 4).all(1).sum()),
        "fact": int(fact.sum()),
        "web": int(web.sum()),
    }


def gradients(engine, modules, batch):
    import torch

    with n.trainable(modules) as params:
        x = base.s.last(engine, batch)
        score = interaction(odds(x)).mean()
        grads = torch.autograd.grad(score, params)
        if not all(torch.isfinite(t).all() for t in grads):
            raise ValueError("Nonfinite gradient")
        return {k: v.sign() for k, v in zip(modules, grads, strict=True)}


def step(modules, grad, keys, sign=1):
    return {
        k: (modules[k].weight.float() * (1 + STEP * sign * grad[k])).to(
            modules[k].weight
        )
        for k in keys
    }


def select(delta):
    rng = random.Random(SEED)
    out = {"top": [], "quiet": [], "random": []}
    if any(not math.isfinite(z) for z in delta.values()):
        raise ValueError("Invalid effect")
    for kind in n.SITES:
        keys = sorted(k for k in delta if "." + kind + "_norm." in k)
        if len(keys) != 26:
            raise ValueError("Incomplete sites")
        top = sorted(keys, key=lambda k: -delta[k])[:PER_KIND]
        rest = [k for k in keys if k not in top]
        quiet = sorted(rest, key=lambda k: abs(delta[k]))[:PER_KIND]
        draw = rng.sample([k for k in rest if k not in quiet], PER_KIND)
        for label, values in zip(out, (top, quiet, draw), strict=True):
            out[label].extend(values)
    return out


def run():
    import torch

    cfg = spec()
    with deployed() as (engine, g):
        modules = n.sites(engine)
        panels = inputs(engine.tok)

        def measure():
            return {k: base.s.last(engine, batch) for k, batch in panels.items()}

        def stats(xs):
            return {k: summary(x, k == "unrelated") for k, x in xs.items()}

        def verify(a, b):
            if any(not torch.equal(x, b[k]) for k, x in a.items()):
                raise ValueError("Changed logits")

        with torch.no_grad():
            raw = measure()
            baseline = stats(raw)
        grad = gradients(engine, modules, panels["discovery"])
        with torch.no_grad():
            verify(raw, measure())
            delta = {}
            for k in modules:
                with n.apply(modules, step(modules, grad, [k]), activations=True):
                    x = base.s.last(engine, panels["discovery"])
                delta[k] = summary(x)["contrast"] - baseline["discovery"]["contrast"]
                if len(delta) % 13 == 0:
                    print("Survey", len(delta), 52, flush=True)
            verify(raw, measure())
            choices = select(delta)
            effects = {}
            for arm, keys in {**choices, "reverse": choices["top"]}.items():
                change = step(modules, grad, keys, -1 if arm == "reverse" else 1)
                with n.apply(modules, change, activations=True):
                    active = measure()
                verify(raw, measure())
                effects[arm] = {"scores": stats(active)}
                key = "focus-" + arm
                if key in FILES:
                    weights, meta = n.export(
                        g,
                        cfg,
                        key,
                        modules,
                        change,
                        source=n.path(SOURCE),
                        destination=path(key),
                    )
                    with n.apply(modules, weights):
                        actual = measure()
                    verify(raw, measure())
                    verify(active, actual)
                    effects[arm]["meta"] = meta
                print(
                    "Tested",
                    arm,
                    [
                        summary(x, s == "unrelated")["correct"]
                        for s, x in active.items()
                    ],
                    flush=True,
                )
    data = {"base": baseline, "changes": delta, "sites": choices, "effects": effects}
    write(DONE, {"spec": cfg, "data": data, "digest": digest(data)})
    checked()


def path(k):
    if k not in ALL:
        raise ValueError("Unknown scale step")
    return n.b.o.t.FOLDER / (k + ".gguf")


def checked():
    result = read(DONE)
    data = result["data"]
    cfg = spec()
    if (
        result["spec"] != cfg
        or digest(data) != result["digest"]
        or data["sites"] != select(data["changes"])
    ):
        raise ValueError("Changed activation study")
    for k in FILES:
        meta = data["effects"][k.removeprefix("focus-")]["meta"]
        if (
            path(k).stat().st_size != cfg["bytes"]
            or read(path(k).with_suffix(".json")) != meta
            or any(meta[key] != v for key, v in cfg.items())
            or meta["format"] != k
            or meta["vectors"] != PER_KIND * 2
            or not 0 < meta["changed"] <= meta["vectors"] * n.b.f.HIDDEN
        ):
            raise ValueError("Invalid focus export")
    return data


def info(k):
    if k in TRAINED:
        import card_practice

        return card_practice.checked(k)
    if k not in FILES:
        raise ValueError("Unknown activation edit")
    return checked()["effects"][k.removeprefix("focus-")]["meta"]


def trials(trained=False):
    import card_practice
    from campaign import Work

    for k in TRAINED if trained else FILES:
        for study, panel in (("rules", n.cmd.rules), ("records", h)):
            yield Work(
                k + "-" + study + "-direct",
                panel.marker(k, "direct"),
                (
                    "flock",
                    ".local/gpu.lock",
                    ".local/research-tools/bin/python",
                    "-u",
                    "memory_watch.py",
                    "block_trial.py",
                    k,
                    study,
                    "direct",
                ),
                (
                    card_practice.DONE if trained else DONE,
                    panel.marker(SOURCE, "direct"),
                    panel.marker("teacher", "direct"),
                ),
            )


def job():
    from campaign import Work

    return Work(
        "card-identity-survey",
        DONE,
        ("./torch-run", "card_focus.py"),
        (n.marker(SOURCE),),
    )


if __name__ == "__main__":
    if not DONE.exists():
        run()
    checked()


def report():
    if not DONE.exists():
        return []
    from condition_report import interval
    from followups import row

    data = checked()
    out = []
    for label, arm in (
        ("Original", "base"),
        ("Selected", "top"),
        ("Quiet", "quiet"),
        ("Random", "random"),
        ("Reverse", "reverse"),
    ):
        scores = data["base"] if arm == "base" else data["effects"][arm]["scores"]
        for k, v in scores.items():
            delta = [
                x - y
                for x, y in zip(v["groups"], data["base"][k]["groups"], strict=True)
            ]
            out.append(
                row(
                    label,
                    k,
                    f"{v['contrast']:+.3f}",
                    f"{sum(delta) / len(delta):+.3f}",
                    interval(delta),
                    v["fact"],
                    v["web"],
                    v["correct"],
                    v["whole"],
                )
            )
    ranking = []
    for k in sorted(data["changes"], key=lambda t: -data["changes"][t]):
        _, i, kind, _ = k.split(".")
        ranking.append(
            row(
                int(i),
                kind.replace("_norm", ""),
                f"{data['changes'][k]:+.4f}",
                next(
                    (group for group, keys in data["sites"].items() if k in keys), "–"
                ),
            )
        )
    return [
        "## Can the model tell whose card it sees?",
        "",
        "Cross two questions with two cards. Each subject and each card appears equally often in both roles. With its own card, a question needs the web. With another subject’s card it needs the catalog. In the unrelated control all cards belong to a third party and all first actions should request the catalog.",
        "",
        "The [intervention](ACTIVATIONS.md#can-a-scale-edit-distinguish-a-relevant-card-from-a-distraction) starts from the refitted original order. Contrast measures the change in log odds of a catalog request versus a web request when the supplied card no longer matches. It should be positive on the first two panels and near zero on the control. Change compares against the same unedited file. Exploratory 95% intervals resample six groups of four together within each panel. Discovery was used for selection. The groups on the control share cards with other groups.",
        "",
        "Catalog, Web and Correct count first tokens only. Whole requires all four first tokens in a group to be right. Neither command arguments nor final decisions enter these counts. Selected and Random are also exported for complete behavior tests. Their activation and reloaded scale interventions must give identical logits on all 72 prompts.",
        "",
        "| Scale change | Panel | Contrast | Change | 95% interval | Catalog | Web | Correct /24 | Whole /6 |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|",
        *out,
        "",
        "### Which scales changed the contrast?",
        "",
        "Each row changes one vector by a 2.5% relative step using the signs of the individual derivatives on the discovery set. Ranking uses the measured change after applying that step. The selected, quiet and random groups each contain three attention and three feed-forward sites. Reverse uses the opposite step at all six selected sites.",
        "",
        "| Layer | Input | Change | Group |",
        "|---:|---|---:|---|",
        *ranking,
        "",
    ]
