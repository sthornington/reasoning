"""Repeat the card order search and a local weight fit on distinct dense checkpoints."""

import argparse
import math
import random
from statistics import mean

import order_reflect as o
from download import MODELS
from followups import row
from infer import Student, path_for
from inquiry import write
from skills_probe import digest
from width_study import read

f, h, rep = o.f, o.f.h, o.rep
ROOT = f.ROOT / "checkpoint-order"
DEPTH = {"student": 26, "middle": 34, "dense": 40}
SOURCE = [17, 20, 22, 24]
CODES = "fc75a26744e55283a9f6f4776da8ca6bad1f2ead7d35d6a669b3697c686a2ab4"
GROUPS = ("First", "Independent")
LABELS = {
    "base": "Original",
    "strong": "Local exchange",
    "mapped": "Relative depth",
    "quiet": "Quiet exchange",
    "random": "Random exchange",
    "full": "Local weight fit",
    "reverse": "Reversed fit",
    "null": "Random sites fit",
}


def marker(role):
    if role not in DEPTH:
        raise ValueError("Unknown checkpoint")
    return ROOT / (role + ".json")


def config(role):
    return {
        "version": 1,
        "checkpoint": list(MODELS[role]),
        "depth": DEPTH[role],
        "source": SOURCE,
        "source_depth": DEPTH["student"],
        "seeds": [h.SEED, rep.SEED],
        "panels": digest(o.panels()),
        "codes": CODES,
        "rank": o.EXTRA,
    }


def groups(values, depth):
    chosen = h.choose(values, depth=depth)
    chosen["mapped"] = [round(i * (depth - 1) / (DEPTH["student"] - 1)) for i in SOURCE]
    rng = random.Random(rep.SEED)
    for key in rep.RANDOM:
        chosen[key] = sorted(rng.sample(range(depth), h.COUNT))
    if len({tuple(chosen[k]) for k in (*rep.RANDOM, "random")}) != 9:
        raise ValueError("Repeated random group")
    return chosen


def targets(engine, prompts):
    def ids(label):
        return {
            engine.tok.encode(prefix + label, add_special_tokens=False)[0]
            for prefix in ("", " ")
        }

    if ids("WEB") != set(h.WEB) or ids("YES") & ids("NO"):
        raise ValueError("Token mismatch")
    batches = {k: h.c.batch(engine.tok, rows) for k, (rows, _) in prompts.items()}
    actual = {
        k: [seq[: end + 1] for seq, end in zip(x.tolist(), last.tolist(), strict=True)]
        for k, (x, last) in batches.items()
    }
    if digest(actual) != CODES:
        raise ValueError("The checkpoints must receive identical inputs")
    return batches, {k: ids(k) for k in ("YES", "NO")}


def fit(layers, captured):
    import torch

    factors = {}
    for i, values in captured.items():
        w = layers[i].mlp.down_proj.weight

        def zeros(n, m, device=w.device):
            return torch.zeros((n, m), dtype=torch.float32, device=device)

        blank = (zeros(o.d.RANK, w.shape[1]), zeros(w.shape[0], o.d.RANK))
        factors[i], _ = o.fit_pair(values, w, blank)
    return factors


def parameters(layers, factors, sign):
    # Empty factors produce exactly zero outside the selected layers.
    for i, layer in enumerate(layers):
        if i in factors:
            a, b = factors[i]
            yield a, sign * b
        else:
            w = layer.mlp.down_proj.weight
            yield w.new_empty((0, w.shape[1])), w.new_empty((w.shape[0], 0))


def experiment(engine, depth, batches, prompts, tokens):
    import torch

    layers = o.s.n.base.core.layers_of(engine)
    if len(layers) != depth:
        raise ValueError("Wrong layer count")

    def last(batch):
        return o.s.n.base.s.last(engine, batch)

    def swap(batch, indices):
        with h.exchange(engine, indices, batch[1]):
            return last(batch)

    train = batches["training"]
    verdict = sorted(set.union(*tokens.values()))
    initial = last(train)
    raw = f.gaps(initial, verdict)
    values = []
    for i in range(depth):
        moved = f.gaps(swap(train, [i]), verdict)
        values.append(mean(x - y for x, y in zip(raw, moved, strict=True)))
        if (i + 1) % 8 == 0:
            print("Scanned", i + 1, "of", depth, flush=True)
    sites = groups(values, depth)
    print("Selected", sites["strong"], "mapped", sites["mapped"], flush=True)
    hold = {g + p: batches[g + p] for g in GROUPS for p in rep.PANELS}
    baseline = {k: last(batch) for k, batch in hold.items()}

    def score(logits):
        return o.summarize(logits, prompts, tokens)

    data = {"single": values, "sites": sites, "scores": {"base": score(baseline)}}
    scores = data["scores"]
    for name, indices in sites.items():
        scores[name] = score({k: swap(batch, indices) for k, batch in hold.items()})
    for name, edits in [
        ("strong", [("full", 1), ("reverse", -1)]),
        ("random", [("null", 1)]),
    ]:
        captured = {}
        with o.positions(layers, train[1], sites[name], capture=captured):
            swap(train, sites[name])
        factors = fit(layers, captured)
        for arm, sign in edits:
            with o.d.install(engine, parameters(layers, factors, sign)):
                changed = {k: last(batch) for k, batch in hold.items()}
            scores[arm] = score(changed)
            if not torch.equal(initial, last(train)):
                raise ValueError("Failed to restore checkpoint")
            first = next(iter(hold))
            with o.d.install(engine, parameters(layers, factors, sign)):
                if not torch.equal(changed[first], last(hold[first])):
                    raise ValueError("Failed to repeat weight edit")
    if not all(torch.equal(baseline[k], last(batch)) for k, batch in hold.items()):
        raise ValueError("Interventions changed original model")
    return data


def validate(config, data):
    if data["sites"] != groups(data["single"], config["depth"]):
        raise ValueError("Changed layer selection")
    if set(data["scores"]) != {*LABELS, *rep.RANDOM}:
        raise ValueError("Missing contrast")
    for scores in data["scores"].values():
        if set(scores) != {g + p for g in GROUPS for p in rep.PANELS}:
            raise ValueError("Missing direction")
        for result in scores.values():
            if (
                len(result["gaps"]) != 12
                or not all(map(math.isfinite, result["gaps"]))
                or not 0 <= result["both"] <= 12
            ):
                raise ValueError("Invalid comparison")


def checked(role):
    doc = read(marker(role))
    if doc["config"] != config(role) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Invalid checkpoint replication")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run(role):
    import torch

    cfg = config(role)
    engine = Student(role=role, direct=True)
    prompts = o.panels()
    batches, tokens = targets(engine, prompts)
    with torch.no_grad():
        data = experiment(engine, DEPTH[role], batches, prompts, tokens)
    validate(cfg, data)
    if cfg != config(role) or not path_for(role).is_dir():
        raise ValueError("Checkpoint conditions changed")
    write(marker(role), {"config": cfg, "data": data, "digest": digest(data)})


def jobs():
    from campaign import Work

    for role in DEPTH:
        yield Work(
            "order-checkpoint-" + role,
            marker(role),
            ("./torch-run", "order_checkpoint.py", role),
            (f.marker("intact"), rep.marker("intact")),
        )


def counts(scores, panel):
    first, second = (scores[panel + p] for p in rep.PANELS)
    gaps = [
        (abs(x) + abs(y)) / 2
        for x, y in zip(first["gaps"], second["gaps"], strict=True)
    ]
    return gaps, first["both"] + second["both"]


def report():
    from card_order_report import contrast

    records = {role: checked(role) for role in DEPTH if marker(role).is_file()}
    if not records:
        return []
    lines = [
        "### Do the search and weight fit repeat on separate checkpoints?",
        "",
        "These [dense checkpoints](ACTIVATIONS.md#can-the-search-and-weight-fit-transfer-to-different-checkpoints) share a model family and prompt tokens. Each starts at BF16 without any local adapter. The selection rule and the weight fit use the same training catalog. We measure them separately on two other catalogs. Lower gaps mean less sensitivity to where the relevant card appears. Both counts the comparisons where the top token was correct in both orders. A model that never gives a verdict can have a small gap. These are first-token probes.",
        "",
        "| Checkpoint | Intervention | Layers | First gap | Both /24 | Independent gap | Both /24 | Lower gap /12 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    comparisons = []
    intervals = []
    for role, data in records.items():
        name = MODELS[role][0].split("-")[-3]
        scores = data["scores"]
        base = counts(scores["base"], "Independent")[0]
        for key, title in LABELS.items():
            layers = data["sites"].get(
                {"full": "strong", "reverse": "strong", "null": "random"}.get(key, key),
                [],
            )
            first, x = counts(scores[key], "First")
            second, y = counts(scores[key], "Independent")
            wins = sum(a > b for a, b in zip(base, second, strict=True))
            lines.append(
                row(
                    name,
                    title,
                    ", ".join(map(str, layers)) or "–",
                    f"{mean(first):.3f}",
                    x,
                    f"{mean(second):.3f}",
                    y,
                    wins if key != "base" else "–",
                )
            )
        for k in ("strong", "mapped"):
            draws = []
            for panel in GROUPS:
                value = mean(counts(scores[k], panel)[0])
                draws.append(
                    sum(
                        value < mean(counts(scores[r], panel)[0])
                        for r in ("random", *rep.RANDOM)
                    )
                )
            comparisons.append(row(name, LABELS[k], *draws))
        for k, control in (("strong", "base"), ("mapped", "base"), ("full", "null")):
            fields = []
            for panel in GROUPS:
                reduction, _, interval = contrast(
                    counts(scores[control], panel)[0], counts(scores[k], panel)[0]
                )
                fields.extend((reduction, interval))
            intervals.append(row(name, LABELS[k], LABELS[control], *fields))
    return [
        *lines,
        "",
        "Lower gap counts the independent exhibits improved over the original after averaging the two comparison directions. Relative depth transfers only the selected positions from the adapted 3.22B model. The fit adds a rank-twelve update at every token in the four local layers. The reversed update uses its negative. The random fit learns the same map at the first random set. The following counts compare the mean gap after each exchange with nine random sets of four layers. These draws can overlap, so this is a descriptive comparison.",
        "",
        "| Checkpoint | Exchange | Random sets beaten on first /9 | On independent /9 |",
        "|---|---|---:|---:|",
        *comparisons,
        "",
        "For each comparison we subtract the intervention's mean absolute gap from the control's. Positive values mean less sensitivity to card order. The weight comparison uses the same fitting procedure at the first random set. Paired 95% intervals resample twelve exhibits with replacement 2,000 times, keeping both directions together. They describe exhibit variation within a checkpoint. They do not cover differences across random layer sets, retraining or architectures.",
        "",
        "| Checkpoint | Intervention | Control | First reduction | 95% interval | Independent reduction | 95% interval |",
        "|---|---|---|---:|---|---:|---|",
        *intervals,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=DEPTH)
    run(parser.parse_args().role)
