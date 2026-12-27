"""Refit only the nominated activation sites using full verified teacher actions."""

import math
import random

import card_focus as f
from host_snapshot import fingerprint
from inquiry import write
from skills_probe import digest
from width_study import read

n, e = f.n, f.e
SETTINGS = {
    "seed": 831056,
    "updates": 24,
    "peak": 0.04,
    "batch": [6, 8, 8],
    "bound": n.SETTINGS["bound"],
}
DONE = f.ROOT / "fit.json"


def curriculum():
    rules, clean = n.lessons()
    rng = random.Random(SETTINGS["seed"])
    copies = []
    for row in clean:
        question, tail = row["user"].split("\n", 1)
        name = question.split()[1].removesuffix(".")
        if name not in e.task.TOPICS or not question.startswith(f"Exhibit {name}."):
            raise ValueError("Unknown subject")
        other = rng.choice([k for k in e.task.TOPICS if k != name])
        card = e.source_text({}, "facts", other)
        if card in row["user"]:
            raise ValueError("Duplicate evidence")
        copies.append({**row, "user": question + "\n" + card + "\n" + tail})
    if len({r["user"] for r in clean + copies}) != 380:
        raise ValueError("Repeated training state")
    return rules, clean, copies


def schedule():
    rng = random.Random(SETTINGS["seed"])
    rules = rng.sample(range(288), 144)
    evidence = rng.sample(range(190), 190)
    for i in range(24):
        js = evidence[i * 8 : i * 8 + 8]
        yield rules[i * 6 : i * 6 + 6] + [288 + j for j in js] + [478 + j for j in js]


def settings():
    src = f.spec()
    return {
        **src,
        "activation": read(f.DONE)["digest"],
        "training": SETTINGS,
        "lessons": digest(curriculum()),
        "schedule": digest(list(schedule())),
    }


def nominated(data, k):
    arm = k.removeprefix("focus-fit-")
    if k not in f.TRAINED:
        raise ValueError("Unknown fit")
    if arm == "all":
        return sorted(data["changes"])
    return data["sites"][arm]


def fit(engine, modules, items):
    import torch
    from torch.nn import functional as F

    losses = []
    with n.trainable(modules) as params:
        opt = torch.optim.AdamW(
            params, lr=SETTINGS["peak"], betas=(0.9, 0.98), weight_decay=0.0, fused=True
        )
        for j, ids in enumerate(schedule(), 1):
            opt.param_groups[0]["lr"] = (
                SETTINGS["peak"]
                * min(j / 4, 1)
                * (0.55 + 0.45 * math.cos(math.pi * j / 24))
            )
            batch = n.transfer.batch(
                [items[i] for i in ids], engine.tok.pad_token_id, "cuda"
            )
            opt.zero_grad(set_to_none=True)
            logits, labels = n.forward(engine, batch)
            token_losses = F.cross_entropy(logits, labels, reduction="none")
            index = batch[1][0]
            spans = torch.bincount(index, minlength=len(ids))
            per_reply = (
                torch.zeros(len(ids), device=logits.device).scatter_add_(
                    0, index, token_losses
                )
                / spans
            )
            parts = per_reply.split([6, (len(ids) - 6) // 2, (len(ids) - 6) // 2])
            loss = sum(p.mean() for p in parts) / 3
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append([float(p.mean().detach()) for p in parts])
            if j % 6 == 0:
                print("Scale step", j, round(float(loss.detach()), 4), flush=True)
        return {key: m.weight.detach().clone() for key, m in modules.items()}, losses


def run():
    import torch

    data = f.checked()
    cfg = settings()
    rows = [q for group in curriculum() for q in group]
    result = {}
    with f.deployed() as (engine, g):
        modules = n.sites(engine)
        inputs = [n.transfer.encode(engine.tok, q) for q in rows]
        panels = f.inputs(engine.tok)

        def logits():
            return {k: f.base.s.last(engine, v) for k, v in panels.items()}

        def compare(x, y):
            if not all(torch.equal(x[k], y[k]) for k in x):
                raise ValueError("Scale comparison failed")

        with torch.no_grad():
            orig = logits()
            fp = fingerprint(engine.model)
            if {k: f.summary(v, k == "unrelated") for k, v in orig.items()} != data[
                "base"
            ]:
                raise ValueError("Unmatched starting state")
        for k in f.TRAINED:
            keys = nominated(data, k)
            print("Training", k, len(keys), flush=True)
            torch.manual_seed(SETTINGS["seed"])
            weights, losses = fit(
                engine, {name: modules[name] for name in keys}, inputs
            )
            with torch.no_grad():
                compare(orig, logits())
                with n.apply(modules, weights, activations=True):
                    active = logits()
                compare(orig, logits())
                decoded, meta = n.export(
                    g,
                    cfg,
                    k,
                    modules,
                    weights,
                    source=n.path(f.SOURCE),
                    destination=f.path(k),
                )
                with n.apply(modules, decoded):
                    deployed = logits()
                compare(active, deployed)
                compare(orig, logits())
                if fingerprint(engine.model) != fp:
                    raise ValueError("Failed parameter rollback")
                result[k] = {
                    "meta": meta,
                    "losses": losses,
                    "scores": {
                        p: f.summary(v, p == "unrelated") for p, v in deployed.items()
                    },
                }
                print("Restored", k, flush=True)
    write(DONE, {"spec": cfg, "data": result, "digest": digest(result)})


def checked(k):
    result = read(DONE)
    cfg = settings()
    data = result["data"]
    if (
        result["spec"] != cfg
        or set(data) != set(f.TRAINED)
        or digest(data) != result["digest"]
    ):
        raise ValueError("Altered training result")
    meta = data[k]["meta"]
    if (
        read(f.path(k).with_suffix(".json")) != meta
        or meta["format"] != k
        or any(meta[key] != v for key, v in cfg.items())
        or f.path(k).stat().st_size != cfg["bytes"]
        or len(data[k]["losses"]) != SETTINGS["updates"]
        or meta["vectors"] != len(nominated(f.checked(), k))
        or not 0 < meta["changed"] <= meta["vectors"] * n.b.f.HIDDEN
    ):
        raise ValueError("Invalid trained scale export")
    return meta


def job():
    from campaign import Work

    return Work(
        "card-identity-practice", DONE, ("./torch-run", "card_practice.py"), (f.DONE,)
    )


if __name__ == "__main__":
    if not DONE.exists():
        run()
    for k in f.TRAINED:
        checked(k)


def report():
    if not DONE.exists():
        return []
    from followups import row

    data = read(DONE)["data"]
    rows = []
    for k, label in f.TRAINED.items():
        meta = checked(k)
        d = data[k]
        rows.append(
            row(
                label,
                meta["vectors"],
                f"{meta['changed']:,}",
                *(d["scores"][q]["correct"] for q in f.SPLITS),
            )
        )
    return [
        "## Can the selected sites learn a full tool decision?",
        "",
        "The [matched refits](ACTIVATIONS.md#can-those-sites-learn-a-complete-decision) restart from the same original-order student. Pair each of 190 verified teacher actions with a version containing an unrelated card and keep the intended answer. Include 144 unaided rule answers in the same 24 updates. Each row reports first-token decisions on 24 trials per panel. Check complete answers separately on the original and changed catalogs, unrelated cards and rules.",
        "",
        "| Refit | Vectors | Changed values | Discovery | Replication | Unrelated |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
