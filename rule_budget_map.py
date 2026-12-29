"""Measure physical channel budgets on whole responses at matched storage."""

from contextlib import ExitStack, contextmanager
from statistics import mean

import rule_choice_map as choice

q, t = choice.q, choice.t
f, cut, narrow = t.f, t.cut, t.narrow
anchor, core = q.anchor, q.core
BUDGETS = (24, 18)
STAGES = ("selection", "check")
SKILLS = ("product", "tool", "logic", "riddle", "arithmetic", "ordering")
SIZE = 8
OPTIONS = {24: ((9, 9), (0, 18), (18, 0)), 18: ((15, 15), (9, 21), (21, 9))}
DEPTHS = (0, 9, 15, 18, 21)


def pairs():
    """Same adapter rank within each pair. Visit higher starting layers first."""
    result = []
    for present in (True, False):
        layers = [i for i in q.LAYERS if (i in anchor.SITES) == present]
        result.extend(zip(layers[::2], layers[1::2], strict=True))
    return sorted(result, reverse=True)


def supplements():
    native = anchor.native
    valid = native.checked()
    data = native.replace(anchor.fit.opening.checked(), valid, tuple(native.SKILLS))
    result = {}
    seen = set()
    for j, key in enumerate(STAGES):
        tasks = {}
        for skill, start in zip(SKILLS[2:], range(0, 8, 2), strict=True):
            steps = sorted(valid[skill]) if skill in valid else list(range(len(data)))
            rows = []
            for step in steps[4 * j : 4 * j + 4]:
                for p, y in data[step][1][start : start + 2]:
                    if tuple(p) in seen:
                        raise ValueError("Repeated original question")
                    seen.add(tuple(p))
                    end, tail = native.lessons.work.split(y)
                    rows.append((p + y[:end], tail))
            tasks[skill] = rows
        result[key] = tasks
    return result


def inputs(tok):
    short = choice.encode(tok)
    extra = supplements()
    used = set()
    out = {}
    for key in STAGES:
        split = {k: short[key][k][:SIZE] for k in SKILLS[:2]} | extra[key]
        for rows in split.values():
            if len(rows) != SIZE:
                raise ValueError("Missing response")
            for p, y in rows:
                if tuple(p) in used or y[-1] != 2 or 2 in y[:-1] or len(y) < 2:
                    raise ValueError("Repeated or malformed decision")
                used.add(tuple(p))
        out[key] = split
    return out


def rank(base, test):
    gains, losses = zip(*(choice.change(base[k], test[k]) for k in SKILLS), strict=True)
    return (
        max(losses),
        sum(losses),
        -sum(gains),
        mean(v for k in SKILLS for _, v in test[k]),
    )


def best(base, values):
    if len(values) != 3:
        raise ValueError("Expected three equal-cost allocations")
    return min(range(3), key=lambda i: (rank(base, values[i]), i))


def layout(budget, choices):
    if len(choices) != len(pairs()) or any(
        type(x) is not int or not 0 <= x < 3 for x in choices
    ):
        raise ValueError("Invalid allocation")
    drops = [None] * len(q.LAYERS)
    for (i, j), k in zip(pairs(), choices, strict=True):
        drops[i], drops[j] = OPTIONS[budget][k]
    if sum(drops) != (cut.COUNT - budget) * len(drops) or sum(
        drops[i] for i in anchor.SITES
    ) != (cut.COUNT - budget) * len(anchor.SITES):
        raise ValueError("Unequal model or adapter cost")
    return drops


def batches(engine, split):
    # Group only similar-length prompts for the full passes.
    return {k: q.pack(engine, items) for k, items in split.items()}


def output_gram(x, w, block):
    import torch

    v = x.float().reshape(len(x), -1, block)
    d = w.float().reshape(len(w), -1, block)
    pieces = torch.einsum("ngb,hgb->gnh", v, d).flatten(1)
    gram = (pieces @ pieces.T).double()
    if not gram.sum() > 0:
        raise ValueError("Empty layer")
    return (gram / gram.sum()).cpu().numpy()


def extra_drops(matrix, first, n):
    # Price an extra deletion against the entire earlier set.
    import numpy as np

    ids = [i for i in range(len(matrix)) if i not in first]
    q = matrix[np.ix_(ids, ids)].copy()
    q[np.diag_indices(len(ids))] += 2 * matrix[np.ix_(ids, first)].sum(1)
    return sorted(first + [ids[j] for j in cut.choose(q, n - len(first), padded=False)])


def group_map(engine, wide, weights, batch):
    # One observation per response, at the position choosing its first token.
    import torch

    recorded = {i: [] for i in q.LAYERS}

    def watch(i):
        def hook(module, args):
            recorded[i].append(args[0][positions].float())

        return hook

    with ExitStack() as stack:
        for i, layer in enumerate(core.layers_of(engine)):
            stack.enter_context(layer.mlp.down_proj.register_forward_pre_hook(watch(i)))
        for x, idx in batch.values():
            rows, cols, _ = idx
            start = torch.cat(
                [rows.new_ones(1, dtype=torch.bool), rows[1:] != rows[:-1]]
            )
            positions = rows[start], cols[start]
            if len(positions[0]) != SIZE:
                raise ValueError("Incomplete activation map")
            core.backbone_of(engine)(input_ids=x, use_cache=False)
    original = narrow.layout()
    plans = []
    for i in q.LAYERS:
        w = wide[i][2].float()
        if i in weights:
            a, b = weights[i]
            w = w + 2 * (b.float() @ a.float())
        gram = output_gram(torch.cat(recorded[i]), w, cut.BLOCK)
        first = original[i]
        plans.append(
            {
                "0": [],
                "9": first,
                **{str(n): extra_drops(gram, first, n) for n in DEPTHS[2:]},
            }
        )
    return plans


def slice_layer(wide, adapter, removed, block):
    import torch

    if not removed:
        return wide, adapter
    groups = len(wide[0]) // block
    if removed != sorted(set(removed)) or not set(removed) < set(range(groups)):
        raise ValueError("Invalid cut")
    keep = torch.tensor(
        [j for j in range(groups) if j not in removed], device=wide[0].device
    )
    idx = (keep[:, None] * block + torch.arange(block, device=keep.device)).flatten()
    trio = tuple(w.index_select(int(j == 2), idx) for j, w in enumerate(wide))
    return trio, None if adapter is None else (
        adapter[0].index_select(1, idx),
        adapter[1],
    )


@contextmanager
def change(engine, copies, drops):
    previous = core.remember(engine)
    try:
        layers = core.layers_of(engine)
        params = []
        for i, n in enumerate(drops):
            tensors, factors = copies[i][n]
            if n:
                core.assign(layers[i], tensors)
            if factors is not None:
                params.append(factors)
        with q.fit.attach(engine, anchor.SITES, params):
            yield
    finally:
        core.restore(engine, previous)


def cache(engine, batch):
    import torch

    import projection_exchange as replay

    body = core.backbone_of(engine)
    samples = {}
    base = {}

    def evaluate(h, b):
        return choice.score(engine.model.lm_head(h).float(), b)

    for k, b in batch.items():
        pos = tuple(b[1][:2])
        state, h = replay.trace(body, (b[0], pos))
        if not torch.equal(h, replay.suffix(body, state, pos, 0)):
            raise ValueError("Changed cached response")
        samples[k] = state, pos
        base[k] = evaluate(h, b)

    def run(i):
        return {
            k: evaluate(replay.suffix(body, s, pos, i), batch[k])
            for k, (s, pos) in samples.items()
        }

    return base, run


def survey(engine, copies, train, base, replay, budget):
    previous = [0] * len(q.LAYERS)
    tests = []
    for step, (i, j) in enumerate(pairs()):

        def compare(before, i=i, j=j, step=step):
            if any(before[:i]):
                raise ValueError("Invalid prefix reuse")
            findings = []
            for k, (a, b) in enumerate(OPTIONS[budget]):
                drops = before.copy()
                drops[i], drops[j] = a, b
                with change(engine, copies, drops):
                    result = replay(i)
                    if (
                        k == 1
                        and step in (0, len(pairs()) // 2)
                        and result != choice.measure(engine, train)
                    ):
                        raise ValueError(
                            "Cached decisions differ from full computation"
                        )
                findings.append(result)
            return findings

        alone = compare([0] * len(previous))
        joint = compare(previous) if step else alone
        decisions = [best(base, values) for values in (alone, joint)]
        previous[i], previous[j] = OPTIONS[budget][decisions[1]]
        tests.append({"alone": alone, "joint": joint, "choice": decisions})
        print(
            "Compared budget", budget, "sites", i, j, "choices", *decisions, flush=True
        )
    return tests
