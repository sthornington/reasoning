"""Measure score offsets, sensitivity to a changed site and swapped queries or source keys."""

import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_balance_trial as b
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
fit, s, r, n = b.fit, b.fit.s, b.r, b.n
ROOT = b.p.ROOT / "inspection"
DONE = ROOT / "verified.json"
ORIGINAL, TRANSFER = "previous", "independent"
PANELS = {ORIGINAL: fit.pos.p, TRANSFER: b.test}
SEED = 941131


def config():
    return {
        "script": checksum(SCRIPT),
        "frozen": read(fit.DONE)["digest"],
        "unrelated": read(r.fit.DONE)["digest"],
        "panels": [read(m.DONE)["digest"] for m in PANELS.values()],
        "seed": SEED,
    }


def values(logits, sites):
    """Two requests for each list, rows aligned by list, columns aligned by answer."""
    import torch

    rows = torch.arange(len(logits))
    margin = logits[rows, sites[:, 0]] - logits[rows, sites[:, 1]]
    signed = torch.where(sites[:, 0] < sites[:, 1], margin, -margin)
    if len(sites) % 2 or not torch.all(
        (sites[::2, 0] < sites[::2, 1]) != (sites[1::2, 0] < sites[1::2, 1])
    ):
        raise ValueError("Expected opposite source order")
    return signed.reshape(-1, 2).mean(1), margin.reshape(-1, 2).mean(1)


def evaluate(m):
    import torch

    ids = m.checked()
    trial = isolated(s)
    trial.held = m
    location = isolated(fit.pos)
    location.p = m
    sites = torch.tensor(location.sites(ids))
    size = m.SIZE
    if int(sites.min()) < 1:
        raise ValueError("Missing preceding key")
    shuffled = torch.randint(
        size, (1000, size), generator=torch.Generator().manual_seed(SEED)
    )
    rows = torch.arange(len(ids))
    data = []
    original = None
    for a in b.ORDER:
        key, w, stop, _ = r.fit.parts(b.head(a))
        positions, mask, x = trial.states(ids, key, stop)
        query = x @ w[:, :-1].T + w[:, -1]
        logits = s.scores(query, positions, mask)
        if a == b.LATE:
            original = logits.clone()
        elif a == b.t.RESTORE:
            if not torch.equal(logits, original):
                raise ValueError("Changed score rollback")
            continue
        bias, signal = values(logits, sites)
        winner = logits.argmax(1)
        hit = winner == sites[:, 0]
        lead = winner == sites.min(1).values
        outside = (winner != sites[:, 1]) & ~hit
        changed = fit.pos.replace_keys(positions, sites, 0)
        control = fit.pos.replace_keys(positions, sites, -1)
        redirected = [
            v.argmax(1) == sites[:, 1]
            for v in (
                s.scores(query[rows ^ 1], positions, mask),
                s.scores(query, changed, mask),
                s.scores(query, control, mask),
            )
        ]
        if not torch.equal(positions, fit.pos.replace_keys(changed, sites, 0)):
            raise ValueError("Changed source rollback")
        for j, form in enumerate(m.TEST):
            ix = slice(j * size * 2, (j + 1) * size * 2)
            ix2 = slice(j * size, (j + 1) * size)
            both = hit[ix].reshape(-1, 2).all(1)
            u, v = bias[ix2], signal[ix2]
            effects = [
                int((both & x[ix].reshape(-1, 2).all(1)).sum()) for x in redirected
            ]
            before = (original[ix].argmax(1) == sites[ix, 0]).reshape(-1, 2).all(1)
            gain = int((both & ~before).sum())
            lost = int((before & ~both).sum())
            change = (both.int() - before.int())[shuffled].sum(1).float()
            limits = torch.quantile(change, torch.tensor([0.025, 0.975])).tolist()
            data.append(
                [
                    a,
                    form,
                    int(lead[ix].sum()),
                    int(outside[ix].sum()),
                    int(hit[ix].sum()),
                    int(both.sum()),
                    gain,
                    lost,
                    *effects,
                    float(u.mean()),
                    float(u.abs().mean()),
                    float(v.mean()),
                    int((v > 0).sum()),
                    *map(int, limits),
                ]
            )
    return data


@cache
def checked(file=DONE):
    fit.checked()
    r.fit.checked()
    for m in PANELS.values():
        m.checked()
    doc = n.STORE.load(file, config())
    for panel, m in PANELS.items():
        vals = doc[panel]
        if [v[:2] for v in vals] != [
            [a, form] for a in b.ORDER[:-1] for form in m.TEST
        ]:
            raise ValueError("Incomplete projections")
        for i, v in enumerate(vals):
            (
                _,
                _,
                first,
                other,
                correct,
                both,
                gain,
                lost,
                query,
                source,
                control,
                mean,
                absolute,
                effect,
                positive,
                lo,
                hi,
            ) = v
            base = vals[i % len(m.TEST)][5]
            if not (
                0 <= other <= 2 * m.SIZE
                and 0 <= first <= 2 * m.SIZE - other
                and 0 <= correct <= 2 * m.SIZE - other
                and all(
                    0 <= x <= both <= correct / 2
                    for x in (query, source, control, gain)
                )
                and 0 <= lost <= base
                and base + gain - lost == both
                and 0 <= positive <= m.SIZE
                and -m.SIZE <= lo <= hi <= m.SIZE
                and all(math.isfinite(x) for x in (mean, absolute, effect))
                and absolute + 1e-5 >= abs(mean)
            ):
                raise ValueError("Invalid intervention counts")
    return doc


def run():
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if DONE.exists():
        return checked()
    fit.checked()
    r.fit.checked()
    cfg = config()
    out = {}
    for name, m in PANELS.items():
        vals = evaluate(m)
        if vals != evaluate(m):
            raise ValueError("Non-repeatable transfers")
        out[name] = vals
        print("Verified score conditions", name, len(vals), flush=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    n.STORE.save(DONE, cfg, out, checked)


def job():
    prev = fit.job()
    return replace(
        prev,
        key="receipts-open-balance-measure",
        marker=DONE,
        command=(*prev.command[:-1], "--receipt-inspect"),
        requires=(fit.DONE, b.test.DONE, r.fit.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
