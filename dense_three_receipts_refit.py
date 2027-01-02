"""Freeze every key and change only the learned query projection with matched reversals."""

from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_attention as f
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
k, q, n = f.k, f.q, f.n
ROOT = k.ROOT / "refit"
DONE = ROOT / "verified.json"
PLAIN, PAIRED, OTHER = ARMS = ("resume", "exchange", "unrelated")
SIZE, COUNT = f.SIZE, f.COUNT
STEPS = 170


def head(a):
    if a not in ARMS:
        raise ValueError("Unknown query correction")
    return ROOT / (a + ".attention")


def config():
    return {
        "script": checksum(SCRIPT),
        "parent": read(f.DONE)["digest"],
        "optimization": STEPS,
    }


def parts(path):
    import numpy as np
    import torch

    data = path.read_bytes()
    if len(data) != SIZE or f.HEADER.unpack_from(data) != f.flags(f.LATE):
        raise ValueError("Wrong attention condition")
    packed = torch.tensor(np.frombuffer(data, dtype="<f4", offset=f.HEADER.size).copy())
    if not torch.isfinite(packed).all():
        raise ValueError("Bad parameters")
    W = packed[: -2 * f.RANK].reshape(2, f.RANK, n.D + 1)
    return W[0], W[1], packed[-2 * f.RANK : -f.RANK], packed[-f.RANK :]


def paired(ids, gold):
    size = 8 * q.SIZES[q.TRAIN]
    if len(ids) < size:
        raise ValueError("Not enough training prompts")
    alt = []
    for i in range(size):
        codes = gold[i if i % 4 == 0 else i ^ 4]
        start = f.location(ids[i], codes)[0]
        if (start == f.location(ids[i], gold[i])[0]) != (i % 4 == 0):
            raise ValueError("Unmatched counterfactual")
        alt.append(start)
    return alt


def donors(a):
    size = 8 * q.SIZES[q.TRAIN]
    if a not in ARMS:
        raise ValueError("Unknown donor")
    if a == PLAIN:
        return list(range(size))
    shift = 0 if a == PAIRED else 8
    return [
        (i ^ 4) + shift if (i ^ 4) + shift < size else (i ^ 4) + shift - size
        for i in range(size)
    ]


def train(x, positions, gold, foil, original, a, valid):
    import torch
    import torch.nn.functional as F

    src = donors(a)
    w = original.clone().requires_grad_()
    optimizer = torch.optim.AdamW([w], lr=0.0008, weight_decay=0)
    targets = gold[: len(src), 0] if a == PLAIN else foil
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        query = x @ w.T
        logits = (query @ positions.transpose(1, 2)) / f.RANK**0.5
        other = (query[src, :1] @ positions[: len(src)].transpose(1, 2)).squeeze(
            1
        ) / f.RANK**0.5
        logits = logits.masked_fill(~valid[:, None, :], -torch.inf)
        other = other.masked_fill(~valid[: len(src)], -torch.inf)
        a_loss = F.cross_entropy(logits.flatten(0, 1), gold.flatten())
        b_loss = F.cross_entropy(other, targets)
        loss = a_loss + b_loss + 0.001 * (w - original).square().sum()
        if not torch.isfinite(loss):
            raise ValueError("Invalid refit")
        loss.backward()
        optimizer.step()
    return w.detach()


def compute():
    import torch

    ids, buf, rows = k.checked()
    key, w, stop, mean = parts(f.head(f.LATE))
    states, queries, valid, gold = f.inputs(ids, buf, rows, 9)
    foil = torch.tensor(
        paired(ids, [[r[2] for r in rows[j : j + 4]] for j in range(0, len(rows), 4)])
    )
    x = torch.cat([queries, torch.ones(*queries.shape[:2], 1)], dim=-1)
    positions = states @ key[:, :-1].T + key[:, -1]
    # The same mask must apply to the original and donor queries.
    positions = torch.cat((positions, stop.expand(len(states), 1, -1)), dim=1)
    valid = torch.cat((valid, torch.ones(len(states), 1, dtype=torch.bool)), dim=1)
    del states
    outputs = {}
    for a in ARMS:
        v = train(x, positions, gold, foil, w, a, valid)
        if not torch.equal(
            v, train(x, positions, gold, foil, w, a, valid)
        ) or torch.equal(w, v):
            raise ValueError("Unstable or null query edit")
        buf = (
            torch.cat([key.flatten(), v.flatten(), stop, mean])
            .numpy()
            .astype("<f4")
            .tobytes()
        )
        outputs[a] = f.HEADER.pack(*f.flags(f.LATE)) + buf
        print("Verified query weights", a, flush=True)
    return outputs


@cache
def checked(file=DONE):
    f.checked()
    doc = n.STORE.load(file, config())
    original = f.head(f.LATE).read_bytes()
    begin = f.HEADER.size + 4 * f.RANK * (n.D + 1)
    end = begin + 4 * f.RANK * (n.D + 1)
    values = set()
    for a in ARMS:
        b = head(a).read_bytes()
        if (
            len(b) != SIZE
            or checksum(head(a)) != doc[a]
            or b[:begin] != original[:begin]
            or b[end:] != original[end:]
        ):
            raise ValueError("Changed a frozen parameter")
        values.add(b)
    if len(values) != len(ARMS) or original in values:
        raise ValueError("Duplicated edit")
    return doc


def run():
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if DONE.is_file():
        return checked()
    f.checked()
    cfg = config()
    weights = compute()
    ROOT.mkdir(parents=True, exist_ok=True)
    for a, v in weights.items():
        head(a).write_bytes(v)
    n.STORE.save(DONE, cfg, {a: checksum(head(a)) for a in ARMS}, checked)


def job():
    prev = f.job()
    return replace(
        prev,
        key="receipts-open-query-fit",
        marker=DONE,
        command=(*prev.command[:-1], "--receipt-query"),
        requires=(f.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
