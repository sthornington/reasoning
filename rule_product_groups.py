"""Localize product-dependent contributions inside one packed feed-forward layer."""

from statistics import mean

import rule_product_files as f

q = f.q
SITE = 23
NUMBER = 3
LABELS = ("restore-high", "restore-low", "remove-low", "remove-high")
ARMS = ("trade-high", "trade-low", "lose-high", "lose-low", "trim-only")


def partitions():
    missing = f.narrow.layout()[SITE]
    if missing[-1] != f.cut.COUNT - 1 or len(missing) != 9:
        raise ValueError("Missing the padded group")
    keep = [i for i in range(f.cut.COUNT) if i not in missing]
    return keep, missing[:-1]


def select(results):
    def rank(groups):
        return sorted(groups, key=lambda i: (mean(q.contrast(results[str(i)][:2])), i))

    kept, missing = map(rank, partitions())
    if set(map(int, results)) != set(kept + missing):
        raise ValueError("Incomplete discovery")
    return {
        key: sorted(selected)
        for key, selected in zip(
            LABELS,
            (missing[-NUMBER:], missing[:NUMBER], kept[:NUMBER], kept[-NUMBER:]),
            strict=True,
        )
    }


def edit(name, selection):
    if name not in ARMS:
        raise ValueError("Unknown exchange")
    small = name == ARMS[-1]
    restore = [] if small else selection["restore-" + name.split("-")[1]]
    remove = selection["remove-high" if name.startswith("lose-") else "remove-low"]
    keep, missing = partitions()
    if not (
        set(restore) <= set(missing)
        and set(remove) <= set(keep)
        and len(set(remove)) == len(remove) == NUMBER
        and len(set(restore)) == len(restore) == (0 if small else NUMBER)
    ):
        raise ValueError("Invalid exchange")
    ids = sorted((set(keep) - set(remove)) | set(restore))
    return ids, [keep.index(i) if i in keep else None for i in ids]


def vectors(x, active, wide, down, factors, keep, missing, block):
    """Compute each group's contribution for an otherwise fixed incoming state."""
    import torch.nn.functional as nn

    gate, up, projection = wide
    a, b = factors
    donor = nn.silu(nn.linear(x, gate)) * nn.linear(x, up)
    terms = {}
    for j, i in enumerate(keep):
        sl = slice(j * block, (j + 1) * block)
        z = active[:, sl].float()
        w = down[:, sl].float() + 2 * (b.float() @ a[:, sl].float())
        terms[i] = nn.linear(z, w)
    for i in missing:
        sl = slice(i * block, (i + 1) * block)
        terms[i] = nn.linear(donor[:, sl].float(), projection[:, sl].float())
    return terms


def trace(engine, batch, wide, factors):
    import torch

    import projection_exchange as replay

    body = q.core.backbone_of(engine)
    layer = body.layers[SITE].mlp
    pos = tuple(batch[1][:2])
    captured = []

    def capture(module, args):
        captured.append(args[0][pos])

    with (
        layer.register_forward_pre_hook(capture),
        layer.down_proj.register_forward_pre_hook(capture),
    ):
        cache, h = replay.trace(body, (batch[0], pos))
    if len(captured) != 2:
        raise ValueError("Unexpected feed-forward pass")
    z = engine.model.lm_head(h).float()
    keep, missing = partitions()
    terms = vectors(
        *captured, wide, layer.down_proj.weight, factors, keep, missing, f.cut.BLOCK
    )

    def patched(delta):
        def change(module, args, out):
            y = out.clone()
            y[pos] = (out[pos].float() + delta).to(out)
            return y

        with layer.down_proj.register_forward_hook(change):
            t = replay.suffix(body, cache, pos, SITE)
            return engine.model.lm_head(t).float()

    check = terms[missing[0]]
    if not (
        torch.equal(z, patched(torch.zeros_like(check)))
        and torch.equal(patched(check), q.intervene(engine, batch, SITE, check))
    ):
        raise ValueError("Cached decoder differs")
    return z, terms, patched


def probes(ids, kept, terms, baseline, score, run):
    """Return responses for matched, swapped, and absent contribution."""
    import torch

    delta = sum(terms[i] for i in ids)
    swap = delta[torch.arange(len(delta), device=delta.device) ^ 1]
    if kept:
        return [baseline, score(run(swap - delta)), score(run(-delta))]
    return [score(run(delta)), score(run(swap)), baseline]


def measure(engine, batch, wide, factors, selection=None):
    import torch

    z, terms, run = trace(engine, batch, wide, factors)

    def score(values):
        return q.summary(values, batch)

    kept, _ = partitions()
    baseline = score(z)

    def evaluate(ids):
        return probes(ids, ids[0] in kept, terms, baseline, score, run)

    singles = {}
    if selection is None:
        for i in sorted(terms):
            singles[str(i)] = evaluate([i])
            if i % 8 == 7:
                print("Measured packed groups", i + 1, flush=True)
        selection = select(singles)
        print("Frozen groups", selection, flush=True)
    bundles = {key: evaluate(selection[key]) for key in LABELS}
    combinations = {}
    for name in ARMS:
        ids, _ = edit(name, selection)
        delta = sum(terms[i] for i in sorted(set(ids) - set(kept))) - sum(
            terms[i] for i in sorted(set(kept) - set(ids))
        )
        combinations[name] = score(run(delta))
    if not torch.equal(z, q.forward(engine, batch)):
        raise ValueError("Activation rollback failed")
    return selection, {
        "baseline": baseline,
        "singles": singles,
        "bundles": bundles,
        "combinations": combinations,
    }
