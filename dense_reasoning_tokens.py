"""Whole earned teacher responses, with a format-matched shuffle and no scoring labels."""

import random
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import dense_reasoning_rank as r

SCRIPT = Path(__file__)
b, q = r.b, r.q
SEED = 27010247


def redistribute(groups, answers, seed=SEED):
    if len(groups) != len(answers):
        raise ValueError("Missing responses")
    perm = list(answers)
    by = defaultdict(list)
    for j, g in enumerate(groups):
        by[g].append(j)
    rng = random.Random(seed)
    for members in by.values():
        values = [answers[j] for j in members]
        rng.shuffle(values)
        for i, text in zip(members, values, strict=True):
            perm[i] = text
    return perm


@cache
def examples(shuffled=False):
    cases, teacher = r.reference(r.TUNE)
    _, opening, follow, _ = teacher.checked(b.LONG)
    index = {(c.system, c.user): (c.skill, "open") for c in cases}
    index.update({q.follow(c): (c.skill, "follow") for c in cases if c.move})
    prompts = q.first(cases) + q.advance(cases, opening)
    rows = [
        (index[key], key, text.strip())
        for key, (text, n, stop) in zip(prompts, opening + follow, strict=True)
        if stop and text.strip()
    ]
    if len(rows) != 336 or len({key for _, key, _ in rows}) != len(rows):
        raise ValueError("Unexpected teacher coverage")
    counts = Counter((skill, turn) for (skill, turn), _, _ in rows)
    expect = {
        (k, "open"): q.N if k in q.INTERACTIVE else q.N * 2
        for k in q.SKILLS
        if k != q.GRID
    }
    expect.update({(k, "follow"): q.N * 2 for k in q.INTERACTIVE})
    if counts != expect:
        raise ValueError("Unexpected teacher tasks")
    if not shuffled:
        return tuple(rows)
    groups, keys, answers = zip(*rows, strict=True)
    other = redistribute(groups, answers)
    if (
        Counter(zip(groups, answers, strict=True))
        != Counter(zip(groups, other, strict=True))
        or list(answers) == other
    ):
        raise ValueError("Control changed the marginal distribution")
    return tuple(zip(groups, keys, other, strict=True))


def encode(tok, example):
    group, (system, user), answer = example
    stem = (
        tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            add_generation_prompt=True,
            tokenize=False,
        )
        + "[THINK][/THINK]Response:"
    )
    start = tok.encode(stem, add_special_tokens=False)
    full = tok.encode(stem + " " + answer, add_special_tokens=False)
    if (
        not start
        or full[: len(start)] != start
        or len(full) <= len(start)
        or len(full) - len(start) >= b.ref.limit(b.DIRECT)
    ):
        raise ValueError("Unstable prefix")
    continuation = full[len(start) :]
    if (
        tok.eos_token_id in continuation
        or tok.decode(continuation, skip_special_tokens=False).strip() != answer
    ):
        raise ValueError("Not a complete reply")
    return group, full, continuation + [tok.eos_token_id]


def encoded(tok, shuffled=False):
    items = [encode(tok, example) for example in examples(shuffled)]
    if Counter(len(x[2]) for x in items) != {2: 312, 5: 24}:
        raise ValueError("Unexpected number of training steps")
    return sorted(items, key=lambda x: len(x[1]))


def batch(items, tok, device):
    import torch

    width = max(len(x[1]) for x in items)
    ids = torch.full((len(items), width), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    targets = torch.full_like(ids, -1)
    for j, (_, tokens, labels) in enumerate(items):
        if (
            len(labels) > len(tokens)
            or labels[-1] != tok.eos_token_id
            or tokens[len(tokens) - len(labels) + 1 :] != labels[:-1]
        ):
            raise ValueError("Incorrect next-token alignment")
        ids[j, -len(tokens) :] = torch.tensor(tokens)
        mask[j, -len(tokens) :] = 1
        targets[j, -len(labels) :] = torch.tensor(labels)
    return tuple(x.to(device) for x in (ids, mask, targets))
