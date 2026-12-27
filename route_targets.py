"""Supervise two earlier stopping points inside the causal window during fitting only."""

from contextlib import contextmanager
from string import ascii_uppercase

from core_fit import backbone_of
from relay_study import panel
from skills_probe import digest

ARMS = {
    "linked": "Earlier answers, same start",
    "rotated": "Earlier answers, rotated start",
    "endpoint": "Final answer at both layers",
}
STOPS = (2, 4)
WEIGHT = 0.25
IGNORE = -100


def assignments(rows, arm):
    """Look up other answers by table, start, and step. Never fill gaps with keys."""
    if arm not in ARMS:
        raise ValueError("Unknown internal supervision")
    lookup = {
        q.prompt: tuple(map(int, q.uid.split("-")[-3:])) for q in panel("depth_fit")
    }
    ids = [lookup[r["user"]] for r in rows]
    answers = {k: r["gold"] for k, r in zip(ids, rows, strict=True)}
    if len(ids) != len(answers):
        raise ValueError("Repeated prompt")
    result = []
    for i, depth, start in ids:
        targets = []
        for step in STOPS:
            if depth <= step or any(
                (i, n, j) not in answers for n in (step, depth) for j in range(3)
            ):
                targets.append(IGNORE)
                continue
            donor = (start + (arm == "rotated")) % 3
            address = (i, depth, start) if arm == "endpoint" else (i, step, donor)
            targets.append(ascii_uppercase.index(answers[address]))
        result.append(targets)
    if not all(any(t[k] != IGNORE for t in result) for k in range(len(STOPS))):
        raise ValueError("Insufficient complete triples")
    return result


def description(targets):
    return {
        "labels": digest(targets),
        "offsets": list(STOPS),
        "weight": WEIGHT,
        "counts": [
            sum(i != IGNORE for i in column) for column in zip(*targets, strict=True)
        ],
    }


def alphabet(engine):
    import torch

    tokens = []
    for letter in ascii_uppercase:
        (token,) = engine.tok.encode(" " + letter, add_special_tokens=False)
        tokens.append(token)
    if len(set(tokens)) != 26:
        raise ValueError("Nonunique letter vocabulary")
    return torch.tensor(tokens, device=engine.model.lm_head.weight.device)


@contextmanager
def guidance(engine, info, rows):
    """At each layer read the last prompt token. No adapter or probe remains after fitting."""
    if "internal" not in info:
        yield None
        return
    import torch
    import torch.nn.functional as F

    from transfer import encode

    targets = assignments(rows, info["arm"])
    if description(targets) != info["internal"] or info["mode"] != "plain":
        raise ValueError("Changed supervision or layout")
    ids = alphabet(engine)
    lengths = set()
    for r in rows:
        x, y = encode(engine.tok, r)
        if len(y) != 2:
            raise ValueError("Expected one token and EOS")
        lengths.add(len(x))
    (length,) = lengths
    body = backbone_of(engine)
    head = engine.model.lm_head
    if (
        head.bias is not None
        or head.weight.requires_grad
        or body.norm.weight.requires_grad
    ):
        raise ValueError("Expected frozen readout")
    weight = head.weight.detach()[ids].float()
    labels = torch.tensor(targets, device=ids.device)
    captured = {}
    handles = []

    def read_at(offset):
        def capture(module, args, h):
            if h.shape[1] != length + 1 or offset in captured:
                raise ValueError("Unexpected training position")
            captured[offset] = h[:, length - 1]

        return capture

    def loss(indices, logits, gold):
        if len(gold) != 2 * len(indices) or set(captured) != set(STOPS):
            raise ValueError("Missing readout or target")
        states = torch.stack([captured.pop(k) for k in STOPS], dim=1)
        pred = F.linear(body.norm(states).float(), weight)
        indices = [i % len(rows) for i in indices]
        ce = F.cross_entropy(
            pred.flatten(0, 1),
            labels[indices].flatten(),
            ignore_index=IGNORE,
            reduction="sum",
        )
        return WEIGHT * ce / len(indices)

    try:
        for stop in STOPS:
            layer = body.layers[info["start"] + stop - 1]
            handles.append(layer.register_forward_hook(read_at(stop)))
        yield loss
    finally:
        for h in handles:
            h.remove()
        captured.clear()
