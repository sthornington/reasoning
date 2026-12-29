"""Swap the missing feed-forward response between problems differing in one operand."""

import math
import random
import re
from contextlib import ExitStack
from statistics import mean

import rule_prefix_edit as p
from skills_probe import digest

anchor, narrow, m, fit, ex = p.anchor, p.narrow, p.m, p.fit, p.ex
cut = narrow.cut
core = m.base.core
SEED = 542317
N = 32
SPLITS = ("discovery", "check", "wording")
CANDIDATES = anchor.SITES
LAYERS = narrow.LAYERS


def examples():
    import rule_anchor_trial as t

    seen = set()
    for q in (*ex.cases(), *t.c.fresh.panel()[0], *t.holdout.panel()[0]):
        if q.domain == "balance":
            a, b, *_ = map(int, re.findall("[0-9]+", q.prompt))
            seen.add(tuple(sorted((a, b))))
    pool = [
        (a, b)
        for a in range(12, 60)
        for b in range(10, 29)
        if b % 10 != 9
        and 100 <= a * b < a * (b + 1) < 1000
        and a * b // 100 == a * (b + 1) // 100
    ]
    random.Random(SEED).shuffle(pool)
    out = []
    for a, b in pool:
        keys = {tuple(sorted((a, d))) for d in (b, b + 1)}
        if not keys & seen:
            seen.update(keys)
            out.append((a, b))
            if len(out) == 2 * N:
                return out
    raise ValueError("Insufficient independent products")


def lessons():
    train, _ = anchor.material()
    return [train[j][0][i][0] for j in range(16) for i in (0, 6, 1 + 6 * (j % 2))]


def inputs(tok, role):
    if role not in SPLITS:
        raise ValueError("Unknown split")
    pairs = examples()[:N] if role == "discovery" else examples()[N:]
    words = (
        "Multiply {} by {}. Return only the integer."
        if role == "wording"
        else "What is {} times {}? Give just the integer."
    )
    items = [(x, y + s) for x, y in pairs for s in (0, 1)]
    prefixes = ex.live.pr.tokenize(
        tok, [(ex.live.DIRECT, words.format(a, b)) for a, b in items]
    )["deliberating"]
    result = []
    for prompt, (a, b) in zip(prefixes, items, strict=True):
        work = f"{a}*{b}={a * b // 100}"
        code = ex.steps.tokens(work)
        if prompt[-1] != 34 or tok.decode(code) != work:
            raise ValueError("Unexpected work encoding")
        result.append((prompt + code, [1048 + (a * b // 10) % 10]))
    for (x, y), (z, w) in zip(result[::2], result[1::2], strict=True):
        changes = [(a, b) for a, b in zip(x, z, strict=True) if a != b]
        if (
            len(changes) != 2
            or any(b != a + 1 or not 1048 <= a < b <= 1057 for a, b in changes)
            or y == w
        ):
            raise ValueError("Unmatched single-digit intervention")
    return result


def pack(engine, items):
    return m.nt.transfer.batch(items, engine.tok.pad_token_id, "cuda")


def forward(engine, batch):
    x, (rows, cols, _labels) = batch
    h = core.backbone_of(engine)(input_ids=x, use_cache=False).last_hidden_state[
        rows, cols
    ]
    return engine.model.lm_head(h).float()


def summary(logits, batch):
    import torch

    target = batch[1][2]
    ix = torch.arange(len(target), device=target.device)
    delta = logits[ix, target] - logits[ix, target[ix ^ 1]]
    correct = (logits.argmax(1) == target).int()
    return [delta.tolist(), correct.tolist()]


def full_output(x, matrices, adapter):
    import torch.nn.functional as F

    gate, up, down = matrices
    z = F.silu(F.linear(x, gate)) * F.linear(x, up)
    return F.linear(z, down) + fit.down_lora.adapter(z, *adapter)


def captures(engine, batch, wide=None):
    pending, delta, sources = {}, {}, {}
    ix = tuple(batch[1][:2])

    def incoming(i):
        def hook(layer, args):
            pending[i] = args[0][ix]

        return hook

    def outgoing(i):
        def hook(layer, args, out):
            sources[i] = args[0][ix].float()
            if wide is not None and i in CANDIDATES:
                parent, params = wide
                val = full_output(pending.pop(i), parent[i], params[i])
                delta[i] = val.float() - out[ix].float()

        return hook

    with ExitStack() as stack:
        for i, l in enumerate(core.layers_of(engine)):
            if wide is not None and i in CANDIDATES:
                stack.enter_context(l.mlp.register_forward_pre_hook(incoming(i)))
            stack.enter_context(l.mlp.down_proj.register_forward_hook(outgoing(i)))
        baseline = forward(engine, batch)
    if pending or sorted(sources) != LAYERS:
        raise ValueError("Incomplete capture")
    return baseline, delta, sources


def intervene(engine, batch, i, change):
    layer = core.layers_of(engine)[i].mlp.down_proj
    ix = tuple(batch[1][:2])

    def hook(layer, args, out):
        y = out.clone()
        y[ix] = (out[ix].float() + change).to(out)
        return y

    with layer.register_forward_hook(hook):
        return forward(engine, batch)


def contrast(arms):
    own, other = arms
    gap = [a - b for a, b in zip(own[0], other[0], strict=True)]
    return [(a + b) * 0.5 for a, b in zip(gap[::2], gap[1::2], strict=True)]


def winners(scores):
    if set(scores) != set(CANDIDATES) or not all(
        math.isfinite(v) for v in scores.values()
    ):
        raise ValueError("Invalid ranking")
    groups = [
        sorted(CANDIDATES[i : i + 4], key=lambda k: (scores[k], k))
        for i in range(0, 16, 4)
    ]
    return {name: [g[k] for g in groups] for name, k in (("high", -1), ("low", 0))}


def survey(engine, batch, wide, sites):
    import torch

    z, deltas, xs = captures(engine, batch, wide)
    swap = torch.arange(len(z), device=z.device) ^ 1
    if not torch.equal(
        z, intervene(engine, batch, sites[0], torch.zeros_like(deltas[sites[0]]))
    ):
        raise ValueError("Identity patch changed logits")
    results = {}
    for i in sites:
        change = deltas[i]
        arms = [
            summary(intervene(engine, batch, i, d), batch)
            for d in (change, change[swap])
        ]
        results[str(i)] = arms
        print(
            "Measured product contrast", i, round(mean(contrast(arms)), 5), flush=True
        )
    if not torch.equal(z, forward(engine, batch)):
        raise ValueError("Patch remained")
    return {"baseline": summary(z, batch), "sites": results}, xs


def allocations(engine, weights, arith, tools, excluded):
    """Compare each deletion relative to summed output energy in each skill."""
    import torch

    results = []
    for i, l in enumerate(core.layers_of(engine)):
        if i in excluded:
            continue
        a, b = weights[i]
        w = l.mlp.down_proj.weight.float() + 2 * (b.float() @ a.float())
        blocks = w.reshape(len(w), cut.KEEP, cut.BLOCK)
        grams = []
        for x in (arith[i], tools[i]):
            z = x.reshape(len(x), cut.KEEP, cut.BLOCK)
            terms = torch.einsum("ngb,hgb->gnh", z, blocks).flatten(1)
            raw = (terms @ terms.T).double()
            if not raw.sum() > 0:
                raise ValueError("Zero layer")
            grams.append((raw / raw.sum()).cpu().numpy())
        matrix = sum(grams) / 2
        drop = cut.choose(matrix, 3, padded=False)
        results.append([i, drop, *[cut.cost(g, drop) for g in grams]])
    if len(results) != 18:
        raise ValueError("Unmatched budget")
    return sorted(results, key=lambda r: (r[2] + r[3], r[0]))


def fingerprint():
    return digest([examples(), lessons()])
