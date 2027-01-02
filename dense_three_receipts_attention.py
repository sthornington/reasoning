"""Fit attention between the decoder state and every prompt position, with a learned stop key."""

import math
import struct
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_keys as k
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
q, t, z, n = k.q, k.t, k.z, k.n
ROOT = k.ROOT / "fit"
DONE = ROOT / "verified.json"
EARLY, LATE, CARRY, MEAN, ROLL = ARMS = ("early", "late", "carry", "mean", "rotate")
RANK = 16
EPOCHS = 24
SEED = 188311
COUNT = 2 * (n.D + 1) * RANK + 2 * RANK
HEADER = struct.Struct("<iiii")
SIZE = HEADER.size + 4 * COUNT


def head(a):
    if a not in ARMS:
        raise ValueError("Unseen attention head")
    return ROOT / (a + ".attention")


def flags(a):
    if a not in ARMS:
        raise ValueError("Unknown prompt condition")
    return (
        RANK,
        k.SITES[a != EARLY],
        6 if a in (CARRY, MEAN, ROLL) else 0,
        1 if a == MEAN else 2 if a == ROLL else 0,
    )


def config():
    return {
        "script": checksum(SCRIPT),
        "capture": read(k.DONE)["digest"],
        "seed": SEED,
        "epochs": EPOCHS,
        "rank": RANK,
    }


def location(ids, targets):
    # Only the three supervised training tokens are eligible as a span label.
    if len(targets) != 4 or targets[-1] != 2 or 2 in targets[:-1]:
        raise ValueError("Invalid continuation")
    matches = [i for i in range(len(ids) - 2) if ids[i : i + 3] == targets[:3]]
    if len(matches) != 1:
        raise ValueError("Unknown or ambiguous target")
    start = matches[0]
    return [start, start + 1, start + 2, k.MAXLEN]


def inputs(ids, buf, rows, site):
    import numpy as np
    import torch
    import torch.nn.functional as F

    m = len(ids)
    raw = np.memmap(k.DONE.with_suffix(".bin"), mode="r", dtype="u1")
    x = np.ndarray(
        (m, k.MAXLEN, n.D),
        dtype="<f2",
        buffer=raw,
        offset=k.SITES.index(site) * k.MAXLEN * n.D * 2,
        strides=(k.STRIDE, 2 * n.D, 2),
    )
    valid = (
        torch.arange(k.MAXLEN)[None, :] < torch.tensor([len(v) for v in ids])[:, None]
    )
    keys = torch.empty(m, k.MAXLEN, n.D)
    for i in range(0, m, 16):
        block = torch.from_numpy(x[i : i + 16].astype("f4"))
        if not torch.isfinite(block).all() or not torch.equal(
            block.norm(dim=-1) > 0, valid[i : i + 16]
        ):
            raise ValueError("Damaged positional trace")
        keys[i : i + 16] = F.normalize(block, dim=-1) * math.sqrt(n.D)
    queries = torch.from_numpy(
        np.stack(
            [
                np.frombuffer(buf, dtype="<f4", count=n.D, offset=r[-1] + 4 * n.D)
                for r in rows
            ]
        )
    ).reshape(m, 4, n.D)
    if not torch.isfinite(queries).all() or (queries.norm(dim=-1) == 0).any():
        raise ValueError("Bad query")
    queries = F.normalize(queries, dim=-1) * math.sqrt(n.D)
    gold = torch.tensor(
        [
            location(v, [r[2] for r in rows[4 * i : 4 * i + 4]])
            for i, v in enumerate(ids)
        ]
    )
    return keys, queries, valid, gold


def fit(keys, queries, valid, gold):
    import numpy as np
    import torch
    import torch.nn.functional as F

    torch.manual_seed(SEED)
    key = torch.nn.Linear(n.D, RANK)
    query = torch.nn.Linear(n.D, RANK)
    stop = torch.nn.Parameter(torch.randn(RANK))
    optimizer = torch.optim.AdamW(
        [*key.parameters(), *query.parameters(), stop], lr=0.001
    )

    def scores(v, x, mask):
        vec = query(x)
        logits = vec @ key(v).transpose(1, 2)
        logits = logits.masked_fill(~mask[:, None, :], -torch.inf)
        return torch.cat((logits, (vec @ stop).unsqueeze(-1)), dim=-1) / math.sqrt(RANK)

    for _ in range(EPOCHS):
        for ids in torch.randperm(len(keys)).split(25):
            optimizer.zero_grad(set_to_none=True)
            y = scores(keys[ids], queries[ids], valid[ids])
            loss = F.cross_entropy(y.flatten(0, 1), gold[ids].flatten())
            if not torch.isfinite(loss):
                raise ValueError("Invalid attention fit")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [*key.parameters(), *query.parameters(), stop], 2.0
            )
            optimizer.step()
    with torch.no_grad():
        y = scores(keys, queries, valid)
        counts = (y.argmax(-1) == gold).sum(0).tolist()
        arr = [
            torch.cat([layer.weight, layer.bias[:, None]], dim=1).flatten()
            for layer in (key, query)
        ]
        arr += [stop, query(queries[:, 0]).mean(0)]
        packed = torch.cat(arr).numpy().astype("<f4")
        if packed.size != COUNT or not np.isfinite(packed).all():
            raise ValueError("Bad serialized attention")
    return packed.tobytes(), counts


@cache
def checked(file=DONE):
    k.checked()
    values = n.STORE.load(file, config())
    for a in ARMS:
        b = head(a).read_bytes()
        if (
            len(b) != SIZE
            or HEADER.unpack_from(b) != flags(a)
            or checksum(head(a)) != values["files"][a]
        ):
            raise ValueError("Damaged attention weights")
        if (
            a not in (EARLY, LATE)
            and b[HEADER.size :] != head(LATE).read_bytes()[HEADER.size :]
        ):
            raise ValueError("Attention weights differ across interventions")
    for a in [EARLY, LATE]:
        v = values["counts"][a]
        if len(v) != 4 or any(not 0 <= j <= len(q.training()) for j in v):
            raise ValueError("Bad training counts")
    return values


def run():
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if DONE.exists():
        return checked()
    train = k.checked()
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    counts = {}
    for a in [EARLY, LATE]:
        args = inputs(*train, flags(a)[1])
        b, c = fit(*args)
        if (b, c) != fit(*args):
            raise ValueError("Unstable fit")
        del args
        counts[a] = c
        for x in ARMS:
            if flags(x)[1] == flags(a)[1]:
                head(x).write_bytes(HEADER.pack(*flags(x)) + b)
        print("Verified training alignments", a, c, flush=True)
    n.STORE.save(
        DONE,
        cfg,
        {"files": {a: checksum(head(a)) for a in ARMS}, "counts": counts},
        checked,
    )


def job():
    task = t.fit.job()
    return replace(
        task,
        key="receipts-open-attention-fit",
        marker=DONE,
        command=(*task.command[:-1], "--receipt-attention"),
        requires=(k.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
