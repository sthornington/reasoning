"""Teach counterfactual thresholds using the frozen 1.71B intervention map."""

import math
import random

import verdict_map as v
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

c, r, p, e = v.c, v.r, v.p, v.e
d, base = c.d, c.base
DONE = v.ROOT / "fits.json"
SHIFTS = (-3, -1, 1, 3)


def substitute(batch, delta):
    """Preserve the evidence, call targets, citations, records and unrelated tasks."""
    if len(batch) != 16 or delta not in SHIFTS:
        raise ValueError("Bad crossing")
    rows = []
    value = float(batch[2]["gold"].split()[-1])
    cutoff = (round(value * 10) + delta) / 10
    tag = batch[2]["gold"].split()[1:]
    for j, item in enumerate(batch[:12]):
        question, rest = item["user"].split("\n", 1)
        op = "at least" if j < 6 else "less than"
        if not question.endswith(op + " 7.0?"):
            raise ValueError("Different teacher question")
        user = question[:-4] + f"{cutoff:.1f}?\n" + rest
        gold = item["gold"]
        if j % 6 in (2, 4, 5):
            label, *tokens = gold.split()
            if (
                tag != tokens
                or (label == "YES") != ((value >= 7) == (j < 6))
                or label not in ("YES", "NO")
            ):
                raise ValueError("Different teacher answer")
            verdict = "YES" if (delta < 0) == (j < 6) else "NO"
            gold = " ".join([verdict, *tokens])
            if (verdict == "YES") != ((value >= cutoff) == (j < 6)) or e.parse(
                gold, True
            ) != ["answer", gold]:
                raise ValueError("Unverified comparison")
        rows.append({**item, "user": user, "gold": gold})
    return rows + batch[12:]


def lessons():
    rng = random.Random(v.SEED)
    shifts = {}
    result = []
    for batch in c.lessons(True):
        card = batch[2]["gold"].split()[1]
        if card not in shifts:
            shifts[card] = rng.sample(SHIFTS, len(SHIFTS))
        result.append(substitute(batch, shifts[card].pop()))
    if len(shifts) != 11 or any(shifts.values()):
        raise ValueError("Failed to counterbalance all training records")
    return result


def decision(logits, gold, idx):
    """Balance the six verdicts separately from the variable length citations."""
    import torch

    first = torch.bincount(idx, minlength=16).cumsum(0).roll(1)
    pick = first[[2, 4, 5, 8, 10, 11]]
    labels = gold[pick].view(2, 3)
    if (
        not torch.isin(labels, labels.new_tensor([v.YES[0], v.NO[0]])).all()
        or not torch.all(labels == labels[:, :1])
        or labels[0, 0] == labels[1, 0]
    ):
        raise ValueError("Unpaired verdicts")
    signs = torch.where(labels.flatten() == v.YES[0], 1, -1)
    return torch.nn.functional.softplus(-signs * v.odds(logits[pick])).mean()


def spec():
    return {
        "version": 1,
        "steps": r.STEPS,
        "rate": d.RATE,
        "seed": c.SEED,
        "rank": d.RANK,
        "alpha": d.ALPHA,
        "locations": read(v.DONE)["digest"],
        "base": p.checked(r.SOURCE)["sha256"],
        "targets": digest(lessons()),
        "objective": list(c.CROSSED),
        "fraction": 0.5,
    }


def run():
    import torch

    from host_snapshot import fingerprint

    cfg = spec()
    survey = v.checked()
    items = lessons()
    records = {}
    with v.deployed() as (engine, g, panels, before):
        fp = fingerprint(engine.model)
        batches = [r.encode(engine, labels) for labels in r.PANELS]
        probes = {k: v.batches(engine.tok, k) for k in v.SPLITS}
        for k, rows in probes.items():
            if v.measure(engine, rows) != survey["probes"][k]["base"]:
                raise ValueError("Baseline changed before fit")

        def verify():
            base.check_equal(before, base.logits(engine, panels))
            if fingerprint(engine.model) != fp:
                raise ValueError("Adapter changed its base")

        for key in c.CROSSED:
            kind, location = key.split("-")
            torch.manual_seed(c.SEED)
            ids = torch.tensor(survey["locations"][location], device="cuda")
            params = d.init(ids, "cuda")
            with torch.enable_grad(), d.install(engine, params, ids):
                losses = r.optimize(
                    engine,
                    [z for pair in params for z in pair],
                    items,
                    d.RATE,
                    decision=decision if kind == "focus" else None,
                )
            verify()
            factors = d.padded(params, ids, p.WIDTH)
            with d.install(engine, factors):
                active = base.logits(engine, panels)
            verify()
            restored = d.export(g, c.path(key), factors)
            with d.install(engine, restored):
                base.check_equal(active, base.logits(engine, panels))
                scores = [r.measure(engine, b) for b in batches]
                measured = {k: v.measure(engine, rows) for k, rows in probes.items()}
            verify()
            records[key] = {
                "losses": losses,
                "scores": scores,
                "verdict": measured,
                "sha256": checksum(c.path(key)),
                "bytes": c.path(key).stat().st_size,
            }
            print(
                key,
                [
                    (k, sum(q["hits"][0] == 4 for q in val))
                    for k, val in measured.items()
                ],
                flush=True,
            )
    validate(records)
    write(DONE, {"spec": cfg, "data": records, "digest": digest(records)})
    checked()


def validate(records):
    if set(records) != set(c.CROSSED):
        raise ValueError("Incomplete adapter comparison")
    for key, rec in records.items():
        if (
            rec["bytes"] != c.path(key).stat().st_size
            or rec["bytes"] != c.path("random").stat().st_size
            or len(rec["losses"]) != r.STEPS
            or any(
                len(a) != 4 or not all(0 <= x < math.inf for x in a)
                for a in rec["losses"]
            )
            or len(rec["scores"]) != 2
            or set(rec["verdict"]) != set(v.SPLITS)
            or any(
                len(rows) != 12
                or not all(
                    len(row["hits"]) == 2
                    and all(0 <= hit <= 4 for hit in row["hits"])
                    and all(map(math.isfinite, row["margin"]))
                    for row in rows
                )
                for rows in rec["verdict"].values()
            )
            or checksum(c.path(key)) != rec["sha256"]
        ):
            raise ValueError("Changed compact fit")
    return records


def checked():
    doc = read(DONE)
    if doc["spec"] != spec() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed threshold study")
    return validate(doc["data"])


def job():
    from campaign import Work

    return Work(
        "verdict-train", DONE, ("./torch-run", "verdict_fit.py"), (v.DONE, c.ROTATED)
    )


if __name__ == "__main__":
    if not DONE.exists():
        run()
    else:
        checked()
