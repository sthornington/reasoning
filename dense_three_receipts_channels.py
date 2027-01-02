"""Disentangle the role of contextualized source keys from the last query."""

import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_swap as s
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
n, q = s.n, s.q
DONE = s.held.ROOT / "channels" / "verified.json"
KINDS = (q.ROUTE, q.CALL)


def config():
    return {
        "script": checksum(SCRIPT),
        "attention": read(s.DONE)["digest"],
        "source": checksum(s.SCRIPT),
    }


def exchange(keys, rows, sites, offset):
    """Within each pair, align by token identity, not whether its span is correct."""
    if offset not in (0, -1):
        raise ValueError("Unknown source sites")
    out = keys.clone()
    for c in (0, 1):
        out[rows, sites[rows, c] + offset] = keys[
            rows ^ 4, sites[rows ^ 4, 1 - c] + offset
        ]
    return out


def compute():
    import torch

    ids = s.held.checked()
    sites = torch.tensor(s.labels(ids))
    key, _, stop, _ = s.trial.fit.parts(s.trial.head(s.f.LATE))
    keys, mask, query = s.states(ids, key, stop)
    rows = torch.tensor([i for i in range(len(ids)) if q.TASKS[i % 4] in KINDS])
    for i in rows.tolist():
        for c in (0, 1):
            u, v = int(sites[i, c]), int(sites[i ^ 4, 1 - c])
            if min(u, v) < 1 or ids[i][u : u + 3] != ids[i ^ 4][v : v + 3]:
                raise ValueError("Misaligned register")
    crossed = exchange(keys, rows, sites, 0)
    previous = exchange(keys, rows, sites, -1)
    if not torch.equal(keys, exchange(crossed, rows, sites, 0)) or not torch.equal(
        keys, exchange(previous, rows, sites, -1)
    ):
        raise ValueError("Key rollback failed")
    raw, alt = sites.T
    docs = []
    count = len(q.panel(q.FRESH))
    samples = torch.randint(
        24, (1000, 24), generator=torch.Generator().manual_seed(308144)
    )

    def hit(g, goal):
        return g.argmax(1) == goal

    for a in s.MODELS:
        _, w, _, _ = s.trial.fit.parts(s.trial.head(a))
        h = query @ w[:, :-1].T + w[:, -1]
        opposite = h[torch.arange(len(h)) ^ 4]
        base = s.scores(h, keys, mask)
        switched = s.scores(h, crossed, mask)
        control = s.scores(h, previous, mask)
        right = hit(base, raw)
        tests = [
            hit(g, alt)
            for g in [
                s.scores(opposite, keys, mask),
                switched,
                control,
                s.scores(opposite, crossed, mask),
            ]
        ]
        for j, form in enumerate(q.TEST):
            for kind in KINDS:
                ix = torch.arange(j * count + q.TASKS.index(kind), (j + 1) * count, 4)
                pair = ix[::2]
                valid = right[pair] & right[pair ^ 4]
                changed = [int((valid & v[pair] & v[pair ^ 4]).sum()) for v in tests]
                diff = switched - control
                shift = diff[ix, alt[ix]] - diff[ix, raw[ix]]
                draws = shift.reshape(24, 2).mean(1)[samples].mean(1)
                limits = torch.quantile(draws, torch.tensor([0.025, 0.975])).tolist()
                docs.append(
                    [
                        a,
                        form,
                        kind,
                        int(valid.sum()),
                        *changed,
                        float(shift.mean()),
                        *limits,
                    ]
                )
    return docs


@cache
def checked(file=DONE):
    s.checked()
    rows = n.STORE.load(file, config())
    if [r[:3] for r in rows] != [
        [a, v, c] for a in s.MODELS for v in q.TEST for c in KINDS
    ]:
        raise ValueError("Incomplete channel study")
    for r in rows:
        if (
            not all(0 <= v <= r[3] <= 24 for v in r[4:8])
            or len(r) != 11
            or not all(math.isfinite(x) for x in r[-3:])
            or r[-2] > r[-1]
        ):
            raise ValueError("Invalid query and key interventions")
    return rows


def run():
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if DONE.exists():
        return checked()
    s.checked()
    cfg = config()
    result = compute()
    if result != compute():
        raise ValueError("Channel replay unstable")
    DONE.parent.mkdir(parents=True, exist_ok=True)
    n.STORE.save(DONE, cfg, result, checked)
    print("Checked all channel comparisons", len(checked()))


def job():
    prev = s.job()
    return replace(
        prev,
        key="receipts-open-query-channels",
        marker=DONE,
        command=(*prev.command[:-1], "--receipt-channels"),
        requires=(s.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
