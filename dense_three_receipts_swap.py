"""Swap the first projected query, keeping all recipient keys fixed. No answer generation here."""

import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_held as held
import dense_three_receipts_query as trial
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
f, k, n, q = trial.f, held.k, held.n, held.q
ROOT = held.ROOT / "measure"
DONE = ROOT / "verified.json"
MODELS = (f.LATE, *trial.fit.ARMS)


def config():
    return {
        "script": checksum(SCRIPT),
        "weights": read(trial.fit.DONE)["digest"],
        "panels": read(held.DONE)["digest"],
        "reader": checksum(trial.fit.SCRIPT),
    }


def labels(ids):
    _, _, training = k.checked()
    tokens = {}
    for i, (_, target) in enumerate(q.training()):
        for j, c in enumerate(target):
            v = training[4 * i + j][2]
            if tokens.setdefault(c, v) != v:
                raise ValueError("Inconsistent digit tokens")
    if len(set(tokens.values())) != 10:
        raise ValueError("Missing digits")
    answers = []
    for s in q.TEST:
        for v in q.panel(s):
            answers.append([tokens[c] for c in (v.key or v.target)] + [2])
    if len(ids) != len(answers):
        raise ValueError("Changed prompt count")
    out = []
    for i, v in enumerate(ids):
        a = f.location(v, answers[i])[0]
        b = a if i % 4 == 0 else f.location(v, answers[i ^ 4])[0]
        if (a == b) != (i % 4 == 0):
            raise ValueError("Bad source match")
        out.append((a, b))
    return out


def states(ids, key, stop):
    import numpy as np
    import torch
    import torch.nn.functional as F

    raw = np.memmap(held.DONE.with_suffix(".bin"), mode="r", dtype="u1")
    x = np.ndarray(
        (len(ids), k.MAXLEN, n.D),
        dtype="<f2",
        buffer=raw,
        strides=(held.STRIDE, 2 * n.D, 2),
    )
    y = np.ndarray(
        (len(ids), n.D),
        dtype="<f4",
        buffer=raw,
        offset=k.MAXLEN * n.D * 2,
        strides=(held.STRIDE, 4),
    )
    v = torch.from_numpy(y.copy())
    if not torch.isfinite(v).all() or (v.norm(dim=-1) == 0).any():
        raise ValueError("Bad held queries")
    query = F.normalize(v, dim=-1) * math.sqrt(n.D)
    mask = (
        torch.arange(k.MAXLEN + 1)[None, :]
        < torch.tensor([len(v) for v in ids])[:, None]
    )
    stack = []
    for i in range(0, len(ids), 16):
        block = torch.from_numpy(x[i : i + 16].astype("f4"))
        if not torch.isfinite(block).all() or not torch.equal(
            block.norm(dim=-1) > 0, mask[i : i + 16, :-1]
        ):
            raise ValueError("Bad held keys")
        normalized = F.normalize(block, dim=-1) * math.sqrt(n.D)
        stack.append(normalized @ key[:, :-1].T + key[:, -1])
    mask[:, -1] = True
    positions = torch.cat([torch.cat(stack), stop.expand(len(ids), 1, -1)], 1)
    return positions, mask, query


def scores(v, positions, mask):
    return (
        (v[:, None, :] @ positions.transpose(1, 2)).squeeze(1) / math.sqrt(f.RANK)
    ).masked_fill(~mask, -math.inf)


def measure(ids):
    import torch

    original, _, stop, _ = trial.fit.parts(trial.head(f.LATE))
    pos, mask, query = states(ids, original, stop)
    choices = torch.tensor(labels(ids))
    count = len(q.panel(q.FRESH))
    rows = torch.arange(len(ids))
    shifted = (rows // count) * count + ((rows ^ 4) + 8) % count
    answer, foil = choices.T
    samples = torch.randint(
        24, (1000, 24), generator=torch.Generator().manual_seed(352197)
    )

    def gap(g):
        return g[rows, foil] - g[rows, answer]

    doc = []
    for a in MODELS:
        key, w, end, _ = trial.fit.parts(trial.head(a))
        if not torch.equal(key, original) or not torch.equal(end, stop):
            raise ValueError("Changed prompt keys")
        v = query @ w[:, :-1].T + w[:, -1]
        base = scores(v, pos, mask)
        swap = scores(v[rows ^ 4], pos, mask)
        other = scores(v[shifted], pos, mask)
        if not torch.equal(base, scores(v, pos, mask)):
            raise ValueError("Query rollback failed")
        wins = base.argmax(1) == answer
        follow = swap.argmax(1) == foil
        sham = other.argmax(1) == foil

        # Signed change relative to the original query, controlling for borrowing
        # a query of the same task from another family.
        margin = gap(swap) - gap(other)
        for j, s in enumerate(q.TEST):
            for kind, name in enumerate(q.TASKS):
                ix = torch.arange(j * count + kind, (j + 1) * count, 4)
                pair = ix[::2]
                both = wins[pair] & wins[pair ^ 4]
                resampled = margin[ix].reshape(24, 2).mean(1)[samples].mean(1)
                lower, upper = torch.quantile(
                    resampled, torch.tensor([0.025, 0.975])
                ).tolist()
                doc.append(
                    [
                        a,
                        s,
                        name,
                        len(ix),
                        int(wins[ix].sum()),
                        int(both.sum()),
                        int(follow[ix].sum()),
                        int(sham[ix].sum()),
                        int((wins[ix] & follow[ix]).sum()),
                        int((both & follow[pair] & follow[pair ^ 4]).sum()),
                        float(margin[ix].mean()),
                        lower,
                        upper,
                    ]
                )
    return doc


@cache
def checked(file=DONE):
    trial.fit.checked()
    held.checked()
    doc = n.STORE.load(file, config())
    if [v[:3] for v in doc] != [
        [a, s, c] for a in MODELS for s in q.TEST for c in q.TASKS
    ]:
        raise ValueError("Missing swap rows")
    for row in doc:
        total, right, both, follow, sham, moved, complete, delta, lo, hi = row[3:]
        if (
            total != 48
            or not all(0 <= x <= total for x in [right, follow, sham])
            or not 0 <= 2 * complete <= 2 * both <= right
            or not 2 * complete <= moved <= min(right, follow)
            or not all(math.isfinite(x) for x in (delta, lo, hi))
            or lo > hi
        ):
            raise ValueError("Invalid paired measurement")
    return doc


def run():
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if DONE.exists():
        return checked()
    trial.fit.checked()
    ids = held.checked()
    cfg = config()
    results = measure(ids)
    if results != measure(ids):
        raise ValueError("Unstable swaps")
    ROOT.mkdir(parents=True, exist_ok=True)
    n.STORE.save(DONE, cfg, results, checked)
    print("Verified query swaps", len(checked()), flush=True)


def job():
    prev = trial.fit.job()
    return replace(
        prev,
        key="receipts-open-query-swap",
        marker=DONE,
        command=(*prev.command[:-1], "--receipt-query-test"),
        requires=(trial.fit.DONE, held.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
