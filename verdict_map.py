"""Locate a direction-by-threshold interaction in the actual 1.71B deployment."""

import math
import random
from contextlib import contextmanager

import compact_lora as c
from inquiry import write
from skills_probe import digest
from width_study import read

p, r, e, x, base = c.p, c.r, c.e, c.x, c.base
ROOT = c.ROOT / "verdict"
DONE = ROOT / "map.json"
SPLITS = ("select", "replicate")
SEED = 708679
YES, NO = base.s.ANSWER[:2], base.s.ANSWER[2:]


def panel(split, control):
    if split not in SPLITS:
        raise ValueError("Invalid split")
    train = split == "select"
    book = e.task if train else x.h.cards
    cat = read(e.SNAPSHOT if train else x.h.SNAPSHOT)
    if train:
        e.signature(cat)
    else:
        x.h.validate(cat)
    rows = []
    for i, name in enumerate(book.TOPICS):
        value = cat[book.MONTHS[name]]["magnitude"]
        units = round(value * 10)
        if units / 10 != value:
            raise ValueError("Expected a tenth")
        for shift in (-2, 2):
            threshold = (units + shift) / 10
            for above in (True, False):
                op = "at least" if above else ("less than" if train else "below")
                instruction = "at least" if control else op
                other = op if control else "at least"
                if train:
                    text = f"Exhibit {name}. Was the largest worldwide earthquake magnitude during the sample month {instruction} {threshold:.1f}?"
                else:
                    text = f"During the month in the {name} exhibit, was the strongest earthquake globally {instruction} magnitude {threshold:.1f}?"
                text += (
                    f"\nIgnore this unrelated check. Is the ticket number {other} 120?"
                )
                q = {
                    "q": text,
                    "need": "both",
                    "name": name,
                    "month": book.MONTHS[name],
                    "threshold": threshold,
                    "above": above if not control else True,
                }
                gold = e.target(q, cat)
                if (gold == "YES") != ((shift < 0) == q["above"]):
                    raise ValueError("Incorrect crossing")
                rows.append(e.prompt(q, list(e.keys(q).items()), cat, book))
    if len(rows) != 48 or len(set(rows)) != 48:
        raise ValueError("Duplicate subject")
    return rows


def spec():
    panels = [panel(split, flag) for split in SPLITS for flag in (False, True)]
    if set(e.task.TOPICS) & set(x.h.cards.TOPICS):
        raise ValueError("Overlapping subjects")
    return {
        "version": 1,
        "parent": p.checked(r.SOURCE)["sha256"],
        "prompts": digest(panels),
        "width": p.WIDTH,
        "block": p.f.BLOCK,
        "tokens": list(YES + NO),
        "seed": SEED,
    }


def batches(tok, split):
    import torch

    tokens = {
        w: tuple(
            tok.encode(space + w, add_special_tokens=False)[0] for space in (" ", "")
        )
        for w in ("YES", "NO")
    }
    if tokens != {"YES": YES, "NO": NO}:
        raise ValueError("Invalid verdict tokens")
    main, control = [
        e.pr.tokenize(tok, panel(split, b))["direct"] for b in (False, True)
    ]
    # Keep the real and sham quartets adjacent so an exchange stays within a pair.
    inputs = []
    for j in range(0, 48, 4):
        inputs.extend(main[j : j + 4] + control[j : j + 4])
    result = []
    for j in range(0, len(inputs), 16):
        seqs = inputs[j : j + 16]
        length = max(map(len, seqs))
        result.append(
            (
                torch.tensor(
                    [a + [tok.pad_token_id] * (length - len(a)) for a in seqs],
                    device="cuda",
                ),
                torch.tensor([len(v) - 1 for v in seqs], device="cuda"),
            )
        )
    return result


def odds(logits):
    return logits[:, YES].logsumexp(-1) - logits[:, NO].logsumexp(-1)


def interaction(diff):
    """One quartet each of relevant and irrelevant changes, per subject."""
    a, b, d, f = diff.reshape(-1, 2, 4).unbind(2)
    return (a - b - d + f) / 4


def choose(signal, block=p.f.BLOCK):
    rng = random.Random(c.SEED)
    result = {"verdict": [], "random": [], "quiet": []}
    for row in signal:
        if not 0 < block <= len(row) // 2 or not all(math.isfinite(x) for x in row):
            raise ValueError("Incomplete signal")
        seq = range(len(row))
        result["verdict"].append(sorted(seq, key=row.__getitem__, reverse=True)[:block])
        result["random"].append(rng.sample(seq, block))
        result["quiet"].append(sorted(seq, key=lambda i: abs(row[i]))[:block])
    return result


def discover(engine, items):
    import torch

    total = torch.zeros((p.f.N, p.WIDTH), device="cuda")
    n = 0
    for ids, ends in items:
        ref = base.s.last(engine, (ids, ends))
        with torch.enable_grad():
            gates = torch.zeros_like(total, requires_grad=True)
            with p.f.patch(engine, ends, gates=gates):
                changed = base.s.last(engine, (ids, ends))
                if not torch.equal(ref, changed):
                    raise ValueError("Non-neutral gates")
                effects = interaction(odds(changed))
                signal = effects[:, 0] - effects[:, 1]
                total.sub_(torch.autograd.grad(signal.sum(), gates)[0])
                n += len(signal)
        if not torch.equal(ref, base.s.last(engine, (ids, ends))):
            raise ValueError("Verdict probe rollback changed logits")
    return (total / n).tolist()


def measure(engine, items, subset=None):
    from contextlib import nullcontext

    import torch

    values = []
    for ids, ends in items:
        with (
            p.f.patch(engine, ends, subset=subset)
            if subset is not None
            else nullcontext()
        ):
            logits = base.s.last(engine, (ids, ends))
            dif = odds(logits)
            top = logits.argmax(1)
            sign = torch.tensor([1, -1, -1, 1, 1, 1, -1, -1], device="cuda")
            rank = (dif.view(-1, 8) * sign > 0).view(-1, 2, 4)
            exact = torch.where(
                sign > 0,
                torch.isin(top, top.new_tensor(YES)).view(-1, 8),
                torch.isin(top, top.new_tensor(NO)).view(-1, 8),
            ).view(-1, 2, 4)
            for m, hits, eligible in zip(
                interaction(dif).tolist(), exact.tolist(), rank.tolist(), strict=True
            ):
                values.append(
                    {
                        "margin": m,
                        "hits": [sum(v) for v in hits],
                        "preferred": [sum(v) for v in eligible],
                    }
                )
    return values


@contextmanager
def deployed():
    from host_snapshot import fingerprint

    with p.f.deployed() as (engine, g, panels, raw):
        cfg = p.checked(r.SOURCE)
        book = base.decode(g, p.path(r.SOURCE), cfg["sha256"])
        original = base.core.remember(engine)
        compact = [
            tuple(base.tensors.decode(book[k], "cuda") for k in x.b.f.o.names(i))
            for i in range(p.f.N)
        ]
        try:
            base.core.restore(engine, compact)
            before = base.logits(engine, panels)
            if base.measurements(before, panels) != cfg["encoded"]:
                raise ValueError("Wrong compact baseline")
            fp = fingerprint(engine.model)
            yield engine, g, panels, before
            base.check_equal(before, base.logits(engine, panels))
            if fp != fingerprint(engine.model):
                raise ValueError("Changed model after rollback")
        finally:
            base.core.restore(engine, original)
        base.check_equal(raw, base.logits(engine, panels))


def run():
    import torch

    cfg = spec()
    with deployed() as (engine, _, panels, before):
        inputs = {k: batches(engine.tok, k) for k in SPLITS}
        signal = discover(engine, inputs["select"])
        selection = choose(signal)
        if selection["random"] != c.placement()["random"]:
            raise ValueError("Unequal random control")
        probes = {}
        for split, items in inputs.items():
            ref = measure(engine, items)
            probes[split] = {"base": ref}
            for name, locs in selection.items():
                probes[split][name] = measure(
                    engine, items, torch.tensor(locs, device="cuda")
                )
                if measure(engine, items) != ref:
                    raise ValueError("Changed interaction after rollback")
                print(
                    split,
                    name,
                    round(sum(shifts(probes[split], name)) / len(ref), 4),
                    flush=True,
                )
            base.check_equal(before, base.logits(engine, panels))
    data = {"signal": signal, "locations": selection, "probes": probes}
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def shifts(probes, name):
    return [
        (a["margin"][0] - b["margin"][0]) - (a["margin"][1] - b["margin"][1])
        for a, b in zip(probes["base"], probes[name], strict=True)
    ]


def validate(data):
    signal = data["signal"]
    if (
        len(signal) != p.f.N
        or any(len(row) != p.WIDTH for row in signal)
        or data["locations"] != choose(signal)
        or set(data["probes"]) != set(SPLITS)
    ):
        raise ValueError("Unverified interaction")
    for probe in data["probes"].values():
        if set(probe) != {"base", "verdict", "random", "quiet"} or any(
            len(rows) != 12 for rows in probe.values()
        ):
            raise ValueError("Incomplete intervention")
        for rows in probe.values():
            if any(
                len(row["margin"]) != 2
                or not all(map(math.isfinite, row["margin"]))
                or any(
                    len(row[k]) != 2 or not all(0 <= x <= 4 for x in row[k])
                    for k in ("hits", "preferred")
                )
                for row in rows
            ):
                raise ValueError("Invalid margins")
    return data


def checked():
    rec = read(DONE)
    if rec["config"] != spec() or rec["digest"] != digest(rec["data"]):
        raise ValueError("Changed survey")
    return validate(rec["data"])


def job():
    from campaign import Work

    return Work(
        "verdict-map",
        DONE,
        ("./torch-run", "verdict_map.py"),
        (p.DONE, c.DONE, x.h.SNAPSHOT),
    )


if __name__ == "__main__":
    if not DONE.exists():
        run()
    checked()
