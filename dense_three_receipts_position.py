"""Condition on question order with the same frozen projections, numbers and site names."""

import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_channels as c
import dense_three_receipts_order as p
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
s, q, n = c.s, p.q, p.n
DONE = p.ROOT / "sites" / "verified.json"


def config():
    return {
        "script": checksum(SCRIPT),
        "channels": read(c.DONE)["digest"],
        "order": read(p.DONE)["digest"],
        "panel": p.validate(),
    }


def sites(ids):
    _, _, rows = s.k.checked()
    code = {}
    for j, (_, v) in enumerate(q.training()):
        for i, ch in enumerate(v):
            x = rows[4 * j + i][2]
            if code.setdefault(ch, x) != x:
                raise ValueError("Encoding changed")
    gold = [
        [code[ch] for ch in v.target] + [2] for form in p.TEST for v in p.panel(form)
    ]
    if len(ids) != len(gold):
        raise ValueError("Wrong order row count")
    return [
        [s.f.location(r, gold[h])[0] for h in (i, i ^ 1)] for i, r in enumerate(ids)
    ]


def replace_keys(keys, pos, offset):
    import torch

    if offset not in (0, -1):
        raise ValueError("Wrong offset")
    row = torch.arange(len(keys))
    out = keys.clone()
    for col in (0, 1):
        out[row, pos[row, col] + offset] = keys[row ^ 1, pos[row ^ 1, 1 - col] + offset]
    return out


def compute():
    import torch

    ids = p.checked()
    pos = torch.tensor(sites(ids))
    reader = isolated(s)
    reader.held = p
    key, _, stop, _ = s.trial.fit.parts(s.trial.head(s.f.LATE))
    keys, mask, x = reader.states(ids, key, stop)
    if int(pos.min()) < 1:
        raise ValueError("Invalid register start")
    exchanged = replace_keys(keys, pos, 0)
    sham = replace_keys(keys, pos, -1)
    for w, k in [(0, exchanged), (-1, sham)]:
        if not torch.equal(keys, replace_keys(k, pos, w)):
            raise ValueError("Failed register restoration")
    total = 2 * p.SIZE
    allrows = torch.arange(len(keys))
    samples = torch.randint(
        p.SIZE, (1000, p.SIZE), generator=torch.Generator().manual_seed(182906)
    )
    result = []
    for arm in s.MODELS:
        _, w, _, _ = s.trial.fit.parts(s.trial.head(arm))
        v = x @ w[:, :-1].T + w[:, -1]
        outputs = [
            s.scores(query, table, mask)
            for query, table in [
                (v, keys),
                (v[allrows ^ 1], keys),
                (v, exchanged),
                (v, sham),
                (v[allrows ^ 1], exchanged),
            ]
        ]
        hits = [
            logits.argmax(1) == pos[:, int(i > 0)] for i, logits in enumerate(outputs)
        ]
        paired = [h[::2] & h[1::2] for h in hits]
        delta = outputs[2] - outputs[1]
        change = delta[allrows, pos[:, 1]] - delta[allrows, pos[:, 0]]
        previous = None
        for j, form in enumerate(p.TEST):
            r = slice(j * total, (j + 1) * total)
            i = slice(j * p.SIZE, (j + 1) * p.SIZE)
            good = paired[0][i]
            diffs = change[r].reshape(p.SIZE, 2).mean(1)
            if not j % 2:
                previous = diffs
            shift = diffs - previous
            limits = torch.quantile(
                shift[samples].mean(1), torch.tensor([0.025, 0.975])
            ).tolist()
            result.append(
                [
                    arm,
                    form,
                    int(hits[0][r].sum()),
                    int(good.sum()),
                    *[int((good & h[i]).sum()) for h in paired[1:]],
                    float(diffs.mean()),
                    float(shift.mean()),
                    *limits,
                ]
            )
    return result


@cache
def checked(file=DONE):
    p.checked()
    c.checked()
    doc = n.STORE.load(file, config())
    if [r[:2] for r in doc] != [[a, form] for a in s.MODELS for form in p.TEST]:
        raise ValueError("Missing crossed condition")
    for r in doc:
        if (
            len(r) != 12
            or not all(0 <= x <= r[3] <= r[2] / 2 <= p.SIZE for x in r[4:8])
            or not all(math.isfinite(x) for x in r[-4:])
            or r[-2] > r[-1]
        ):
            raise ValueError("Invalid order measurements")
    return doc


def job():
    prev = c.job()
    return replace(
        prev,
        key="receipts-open-order-measure",
        marker=DONE,
        command=(*prev.command[:-1], "--receipt-order"),
        requires=(p.DONE, c.DONE),
    )


def run():
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if DONE.exists():
        return checked()
    c.checked()
    p.checked()
    cfg = config()
    data = compute()
    if data != compute():
        raise ValueError("Unstable measured attention")
    DONE.parent.mkdir(exist_ok=True, parents=True)
    n.STORE.save(DONE, cfg, data, checked)
    print("Verified order effects", len(checked()))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
