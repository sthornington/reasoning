"""Control conditional label frequency at a fixed training budget."""

import itertools
import random
from collections import Counter

import rule_names as names

r = names.r
SEED = 812713


def assignments(candidates, winners, uid, balanced):
    """Use six distinct reassignments in each arm, with the same epoch shuffle."""
    hit = sorted(winners)
    other = sorted(set(candidates) - set(winners))
    if len(hit) != 2 or len(other) != 2 or len(set(candidates)) != 4:
        raise ValueError("Invalid label partition")
    start = hit + other
    rng = random.Random(f"{SEED}-{uid}")
    variants = []
    for u, v in itertools.combinations(start, 2):
        first = [u, v]
        second = [x for x in start if x not in first]
        rng.shuffle(first)
        rng.shuffle(second)
        variants.append(first + second)
    if not balanced:
        variants = [
            [*first, *last]
            for first in itertools.permutations(hit)
            for last in itertools.permutations(other)
        ] + [variants[1], variants[4]]
    rng.shuffle(variants)
    if len(set(map(tuple, variants))) != 6:
        raise ValueError("Repeated assignment")
    counts = Counter(x for order in variants for x in order[:2])
    if [counts[x] for x in start] != ([3, 3, 3, 3] if balanced else [5, 5, 1, 1]):
        raise ValueError("Incorrect label balance")
    return [dict(zip(start, order, strict=True)) for order in variants]


def curriculum(pairs, balanced):
    epochs = [[] for _ in range(6)]
    families = {}
    for pair in pairs:
        if len(pair) != 2 or any(not uid.startswith("train-") for uid, _, _ in pair):
            raise ValueError("Not a training pair")
        if pair[0][0].startswith("train-riddle-"):
            for out in epochs:
                out.append(pair)
            continue
        group = pair[0][0].rsplit("-", 2)[0]
        labels = [names.solve(prompt) for _, prompt, _ in pair]
        candidates = names.roles(pair[0][1])
        if any(
            uid.rsplit("-", 2)[0] != group
            or names.roles(prompt) != candidates
            or labels[i].casefold() != target.casefold()
            for i, (uid, prompt, target) in enumerate(pair)
        ):
            raise ValueError("Invalid counterfactual")
        order = assignments(candidates, labels, group, balanced)
        if families.setdefault(group, order) != order:
            raise ValueError("Inconsistent names across negations")
        for out, mapping in zip(epochs, order, strict=True):
            swapped = []
            for (uid, prompt, target), label in zip(pair, labels, strict=True):
                text = names.WORD.sub(lambda x, m=mapping: m.get(x[0], x[0]), prompt)
                if names.solve(text) != mapping[label] or set(names.roles(text)) != set(
                    candidates
                ):
                    raise ValueError("Changed task")
                if target != label:
                    raise ValueError("Unexpected teacher casing")
                swapped.append((uid, text, mapping[label]))
            out.append(swapped)
    return epochs


def encode(tok, epochs):
    f = names.split.f
    out = []
    for epoch in epochs:
        prompts = sorted({(r.live.DIRECT, q) for pair in epoch for _, q, _ in pair})
        tokens = r.live.pr.tokenize(tok, prompts)["direct"]
        expected = dict(zip(prompts, tokens, strict=True))
        out.append(f.encode(tok, epoch, False, expected=expected))
    if not out or len(out) != f.EPOCHS or len({len(q) for q in out}) != 1:
        raise ValueError("Incomplete training schedule")
    return out
