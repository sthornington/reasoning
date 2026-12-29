"""Select changes by broken whole responses under causal teacher forcing."""

from contextlib import contextmanager
from statistics import mean

import rule_keep_turns as turns
import rule_product_trade as t
from skills_probe import digest

g, q = t.g, t.q
SITE = g.SITE
SKILLS = ("product", "tool")
STAGES = ("selection", "check")
SIZE = 32
INDICES = (0, 1, 8, 11)
TRIPLES = tuple(f"r{i}-a{j}" for i in range(3) for j in range(2))


def examples():
    tools = turns.material()
    result = {}
    for j, key in enumerate(STAGES):
        questions = []
        for x, b in q.examples()[16 * j : 16 * (j + 1)]:
            for y in (b, b + 1):
                questions.append(
                    {
                        "system": q.ex.live.DIRECT,
                        "user": f"What is {x} times {y}? Give just the integer.",
                        "gold": str(x * y),
                    }
                )
        actions = [topic[i] for topic in tools[j][:8] for i in INDICES]
        result[key] = dict(zip(SKILLS, (questions, actions), strict=True))
    all_rows = [
        (v["system"], v["user"])
        for s in result.values()
        for rows in s.values()
        for v in rows
    ]
    if len(set(all_rows)) != len(all_rows) or len(all_rows) != SIZE * 4:
        raise ValueError("Unexpected calibration coverage")
    return result


def encode(tok):
    batches = {}
    prompts = set()
    for stage, tasks in examples().items():
        batches[stage] = {}
        for key, rows in tasks.items():
            pairs = []
            for r in rows:
                p, y = q.m.nt.transfer.encode(tok, r)
                if (
                    tuple(p) in prompts
                    or p[-4:] != [34, 35, 6566, 1058]
                    or not 2 <= len(y) <= 24
                    or y[-1] != 2
                    or 2 in y[:-1]
                    or tok.decode(y[:-1]).strip() != r["gold"]
                ):
                    raise ValueError("Unmatched decision tokens")
                prompts.add(tuple(p))
                pairs.append((p, y))
            batches[stage][key] = pairs
    return batches


def score(logits, batch):
    import torch

    rows, _, labels = batch[1]
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite response")
    correct = logits.argmax(-1) == labels
    loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    values = loss.cpu().double().tolist()
    matched = correct.cpu().tolist()
    by = rows.cpu().tolist()
    result = []
    for i in range(len(batch[0])):
        ids = [j for j, row in enumerate(by) if row == i]
        if not ids or labels[ids[-1]].item() != 2:
            raise ValueError("No stop decision")
        result.append([all(matched[j] for j in ids), mean(values[j] for j in ids)])
    return result


def hits(v):
    return {i for i, (ok, _) in enumerate(v) if ok}


def change(base, value):
    prev, after = hits(base), hits(value)
    return len(after - prev), len(prev - after)


def rank(base, value):
    gains, losses = zip(*(change(base[k], value[k]) for k in SKILLS), strict=True)
    return (
        max(losses),
        sum(losses),
        -sum(gains),
        mean(v for rows in value.values() for _, v in rows),
    )


def singles():
    kept, missing = g.partitions()
    return {
        str(i): ([i], []) if i in kept else ([], [i]) for i in sorted(kept + missing)
    }


def combinations(base, individual):
    def order(ids):
        return sorted(ids, key=lambda i: (rank(base, individual[str(i)]), i))

    kept, missing = map(order, g.partitions())
    return {
        f"r{i}-a{j}": [
            sorted(kept[3 * i : 3 * i + 3]),
            sorted(missing[3 * j : 3 * j + 3]),
        ]
        for i in range(3)
        for j in range(2)
    } | {"trim": [sorted(kept[:3]), []]}


def best(base, tested):
    return min(TRIPLES, key=lambda name: (rank(base, tested[name]), name))


def gather(removal, addition):
    kept, missing = g.partitions()
    if (
        not set(removal) <= set(kept)
        or not set(addition) <= set(missing)
        or len(set(removal)) != len(removal)
        or len(set(addition)) != len(addition)
    ):
        raise ValueError("Not a physical group change")
    ids = sorted(set(kept) - set(removal) | set(addition))
    return ids, [kept.index(i) if i in kept else None for i in ids]


def matrix_set(wide, old, change):
    import torch

    ids, columns = gather(*change)
    group = torch.tensor(ids, device=wide[0].device)
    ix = (
        group[:, None] * t.cut.BLOCK + torch.arange(t.cut.BLOCK, device=group.device)
    ).flatten()
    tensors = tuple(w.index_select(int(i == 2), ix) for i, w in enumerate(wide))
    a, b = old
    return tensors, (t.remap(a, columns, t.cut.BLOCK), b)


@contextmanager
def patch(engine, wide, old, change):
    layer = q.core.layers_of(engine)[SITE]
    before = q.core.remember(engine)[SITE]
    tensors, factors = matrix_set(wide, old, change)
    try:
        q.core.assign(layer, tensors)
        with q.fit.attach(engine, [SITE], [factors]):
            yield
    finally:
        q.core.assign(layer, before)


def measure(engine, batches):
    return {k: score(q.forward(engine, b), b) for k, b in batches.items()}


def cached(engine, batches):
    import torch

    import projection_exchange as replay

    body = q.core.backbone_of(engine)
    data = {}
    initial = {}
    for k, b in batches.items():
        pos = tuple(b[1][:2])
        cache, h = replay.trace(body, (b[0], pos))
        data[k] = cache, pos
        if not torch.equal(h, replay.suffix(body, cache, pos, SITE)):
            raise ValueError("Changed cached baseline")
        initial[k] = score(engine.model.lm_head(h).float(), b)

    def run():
        values = {}
        for k, (cache, pos) in data.items():
            h = replay.suffix(body, cache, pos, SITE)
            values[k] = score(engine.model.lm_head(h).float(), batches[k])
        return values

    return initial, run


def survey(engine, batches, wide, old, changes=None):
    # All other layers and their adapters remain in place throughout this study.
    with q.fit.attach(engine, [SITE], [old]):
        base, replay = cached(engine, batches)
    computed = {}

    def run(change, verify=False):
        index = digest(change)
        if index in computed and not verify:
            return computed[index]
        with patch(engine, wide, old, change):
            value = replay()
            if verify and value != measure(engine, batches):
                raise ValueError("Decoder suffix failed full replay")
        computed[index] = value
        return value

    if run([[], []], True) != base:
        raise ValueError("Identity changed predictions")
    individuals = {}
    if changes is None:
        for label, change in singles().items():
            individuals[label] = run(list(change))
            if len(individuals) % 8 == 0:
                print(
                    "Verified single additions or deletions",
                    len(individuals),
                    flush=True,
                )
        changes = combinations(base, individuals)
        previous = t.records()["selection"]
        changes["swap"] = [previous["remove-low"], previous["restore-high"]]
        changes["prior-trim"] = [previous["remove-low"], []]
    tests = {label: run(delta, label == TRIPLES[0]) for label, delta in changes.items()}
    with q.fit.attach(engine, [SITE], [old]):
        if measure(engine, batches) != base:
            raise ValueError("Failed to restore complete decisions")
    return changes, {"baseline": base, "singles": individuals, "tests": tests}
