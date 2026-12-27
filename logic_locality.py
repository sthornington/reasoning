"""Replay the physical edit on every subset of four disjoint token positions."""

import hashlib
import itertools
import math
from contextlib import contextmanager
from statistics import mean

import logic_groups as g
import logic_map as m
from core_fit import backbone_of
from skills_probe import digest

PARTS = {"letter": 1, "count": 2, "answer": 4, "other": 8}
FULL = sum(PARTS.values())
SPLIT = "rep"


def regions(ids, ends):
    """Resolve the two manipulated tokens from matched input IDs, without answers."""
    import torch

    if len(ids) % 4 or not torch.all(ends.view(-1, 4) == ends[::4, None]):
        raise ValueError("Unmatched quartets")
    index = torch.arange(len(ids), device=ids.device)
    letter = ids != ids[index ^ 1]
    count = ids != ids[index ^ 2]
    pos = torch.arange(ids.shape[1], device=ids.device)[None, :]
    answer = pos == ends[:, None]
    if (
        not torch.all(letter.sum(-1) == 1)
        or not torch.all(count.sum(-1) == 1)
        or torch.any(letter & count)
        or torch.any((letter | count) & (pos >= ends[:, None]))
    ):
        raise ValueError("Ambiguous premise")
    return (
        letter.long()
        + 2 * count.long()
        + 4 * answer.long()
        + 8 * (~(letter | count | answer)).long()
    )


def batches(engine):
    import torch

    gold = [
        engine.tok.encode(" " + q.gold, add_special_tokens=False)
        for q in g.panel(SPLIT)
    ]
    if any(len(y) != 1 for y in gold):
        raise ValueError("Expected a single letter")
    offset = 0
    for ids, ends, choices in m.batches(engine.tok, SPLIT):
        stop = offset + len(ids)
        labels = torch.tensor([y[0] for y in gold[offset:stop]], device=ids.device)
        yield ids, ends, choices, labels, regions(ids, ends)
        offset = stop
    if offset != len(gold):
        raise ValueError("Missing test case")


@contextmanager
def intervene(modules, edits, mask):
    import torch
    import torch.nn.functional as F

    def apply(w):
        def substitute(module, args, output):
            return torch.where(mask[..., None], F.linear(args[0], w), output)

        return substitute

    hooks = []
    try:
        for module, new in zip(modules, edits, strict=True):
            if module.bias is not None or module.weight.shape != new.shape:
                raise ValueError("Incompatible projection")
            hooks.append(module.register_forward_hook(apply(new)))
        yield
    finally:
        for h in hooks:
            h.remove()


def measure(engine, sample):
    import torch

    ids, ends, choices, gold, _ = sample
    h = backbone_of(engine)(input_ids=ids, use_cache=False).last_hidden_state
    logits = engine.model.lm_head(
        h[torch.arange(len(h), device=ids.device), ends]
    ).float()
    # The two alternatives and their signs stay identical across the stable control.
    pair = logits.gather(1, choices)
    shift = (pair[:, 0] - pair[:, 1]).reshape(-1, 2, 2).mean(-1)
    delta = shift[:, 0] - shift[:, 1]
    correct = (logits.argmax(dim=-1) == gold).reshape(-1, 4)
    rows = torch.stack((delta, correct.sum(-1), correct.all(-1)), dim=-1).tolist()
    return hashlib.sha256(logits.contiguous().cpu().numpy().tobytes()).hexdigest(), rows


def observe(engine):
    return digest([measure(engine, s)[0] for s in batches(engine)])


def survey(engine, modules, edits):
    cases = {str(i): [] for i in range(FULL + 1)}
    originals = []
    results = []
    for sample in batches(engine):
        before, rows = measure(engine, sample)
        originals.append(before)
        cases["0"].extend(rows)
        for i in range(1, FULL + 1):
            with intervene(modules, edits, (sample[-1] & i) != 0):
                state, rows = measure(engine, sample)
            cases[str(i)].extend(rows)
            if i == FULL:
                results.append(state)
        if measure(engine, sample)[0] != before:
            raise ValueError("Failed token rollback")
    record = {
        "split": g.identity(SPLIT),
        "before": digest(originals),
        "after": digest(results),
        "cases": cases,
    }
    check(record)
    return record


def check(data):
    if data["split"] != g.identity(SPLIT) or set(data["cases"]) != {
        str(i) for i in range(FULL + 1)
    }:
        raise ValueError("Unmatched token survey")
    for groups in data["cases"].values():
        if len(groups) * 4 != len(g.panel(SPLIT)):
            raise ValueError("Missing group")
        for score, correct, solved in groups:
            if (
                not math.isfinite(score)
                or correct not in range(5)
                or solved != int(correct == 4)
            ):
                raise ValueError("Invalid group")
    return data


def attribute(values):
    """Average marginal effects over all orders of applying the positional edits."""
    if len(values) != FULL + 1 or not all(map(math.isfinite, values)):
        raise ValueError("Missing intervention")
    changes = {k: [] for k in PARTS}
    for order in itertools.permutations(PARTS):
        mask = 0
        for part in order:
            other = mask | PARTS[part]
            changes[part].append(values[other] - values[mask])
            mask = other
    results = [mean(changes[k]) for k in PARTS]
    if not math.isclose(sum(results), values[FULL] - values[0], abs_tol=1e-6):
        raise ValueError("Nonadditive allocation")
    return results


def summarize(data):
    rows = check(data)["cases"]
    shifts = [mean(r[0] for r in rows[str(i)]) for i in range(FULL + 1)]
    return [sum(v[j] for v in rows[str(i)]) for j in (1, 2) for i in (0, FULL)] + [
        shifts[-1] - shifts[0],
        *attribute(shifts),
    ]
