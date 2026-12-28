"""Distill checked decisions with and without short executable intermediate states."""

import argparse
import math

import card_focus
import state_lessons as lessons
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d, n, live = lessons.d, lessons.n, lessons.live
ROOT = n.b.BASE / "state"
NATIVE = {"steps": "Worked steps", "answers": "Answers only"}
ARMS = {"worked": "Worked, prefixed", **NATIVE, "brief": "Answers, prefixed"}
LR = 0.0005
SEED = 271665
END = live.reserve.END


def marker(k):
    if k not in ARMS:
        raise ValueError("Unexpected lesson arm")
    return ROOT / k / "fit.json"


def path(k):
    return marker(k).with_name("down.gguf")


def spec(k, items=None):
    marker(k)
    return {
        "version": 1,
        "arm": k,
        "model": n.b.checked(n.SOURCE)["sha256"],
        "rank": d.RANK,
        "alpha": d.ALPHA,
        "seed": SEED,
        "lr": LR,
        "steps": lessons.STEPS,
        **({"close": END[:1]} if k in NATIVE else {}),
        "content": lessons.identity(lessons.lessons() if items is None else items),
    }


def training_batch(batch, k):
    # Match the closure, final answers and teacher decisions within each comparison.
    # Every exercise contributes equal weight, regardless of token count.
    if k not in ARMS:
        raise ValueError("Unknown training mode")
    qs, teacher = batch
    close = END[:1] if k in NATIVE else END
    records = []
    weights = []
    for x, work, answer in qs:
        steps = work if k in ("worked", "steps") else []
        records.append((x, steps + close + answer))
        weights += [0.45 / len(steps)] * len(steps) if steps else []
        weights += [0.15 / len(close)] * len(close)
        weights += [(0.4 if steps else 0.85) / len(answer)] * len(answer)
    for x, y in teacher:
        records.append((x, y))
        weights += [1 / len(y)] * len(y)
    return records, weights


def fit(engine, k, items, *, width=n.b.WIDTH):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(SEED)
    pairs = d.init([range(width)] * n.b.f.N, "cuda")
    flat = [z for pair in pairs for z in pair]
    opt = torch.optim.AdamW(flat, lr=LR, betas=(0.9, 0.98), weight_decay=0, fused=True)
    losses = []
    with torch.enable_grad(), d.install(engine, pairs):
        for i, items_batch in enumerate(items, 1):
            records, weights = training_batch(items_batch, k)
            batch = n.transfer.batch(records, engine.tok.pad_token_id, "cuda")
            opt.param_groups[0]["lr"] = (
                LR * min(1, i / 5) * (0.55 + 0.45 * math.cos(math.pi * i / len(items)))
            )
            opt.zero_grad(set_to_none=True)
            logits, labels = n.forward(engine, batch)
            ce = F.cross_entropy(logits, labels, reduction="none")
            loss = (ce * ce.new_tensor(weights)).sum() / len(records)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flat, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
            if i % 8 == 0:
                print(k, i, round(sum(losses[-8:]) / 8, 4), flush=True)
    return [(a.detach().half(), b.detach().half()) for a, b in pairs], losses


def divergence(rows, steps):
    # Condition on the same suffix after each prompt, stopping strictly
    # before the first point that would disclose the changed target.
    result = []
    for (x, s, a), (y, t, b) in zip(rows[::2], rows[1::2], strict=True):
        left = (s if steps else []) + END + a
        right = (t if steps else []) + END + b
        j = next((i for i, (u, v) in enumerate(zip(left, right)) if u != v), None)
        if x == y or j is None or left[j] in (2, 35) or right[j] in (2, 35):
            raise ValueError("No distinguishing decision")
        for prompt, u, v in ((x, left[j], right[j]), (y, right[j], left[j])):
            result.append((prompt + left[:j], u, v))
    return result


def prepare(tok, replica):
    rows = lessons.encode(tok, [v for p in lessons.probe(replica) for v in p])
    return [divergence(rows, flag) for flag in (True, False)]


def predict(engine, panels):
    import torch

    result = []
    for panel in panels:
        outputs = []
        for i in range(0, len(panel), 16):
            qs = panel[i : i + 16]
            batch = n.transfer.batch(
                [(x, [y]) for x, y, _ in qs], engine.tok.pad_token_id, "cuda"
            )
            l, y = n.forward(engine, batch)
            v = y.new_tensor([r[2] for r in qs])
            idx = torch.arange(len(qs), device=y.device)
            outputs.append(
                torch.stack([l[idx, y] - l[idx, v], (l.argmax(1) == y).float()], 1)
            )
        result.append(torch.cat(outputs))
    return torch.stack(result)


def summary(value):
    return [
        {
            "margin": x[:, 0].view(-1, 2).mean(1).tolist(),
            "both": int(x[:, 1].bool().view(-1, 2).all(1).sum()),
        }
        for x in value
    ]


def tokenize(engine, items):
    tok = engine.tok
    live.pr.verified_inputs(tok)
    return lessons.encode_all(tok, items), [
        prepare(tok, flag) for flag in (False, True)
    ]


def run(k):
    import torch

    items = lessons.lessons()
    cfg = spec(k, items)
    path(k).parent.mkdir(parents=True, exist_ok=True)
    with card_focus.deployed(n.SOURCE) as (engine, g), torch.no_grad():
        batches, panels = tokenize(engine, items)

        def probe():
            return torch.stack([predict(engine, p) for p in panels])

        before = probe()
        params, losses = fit(engine, k, batches)
        if not torch.equal(before, probe()):
            raise ValueError("Base drift after training")
        with d.install(engine, params):
            active = probe()
        exported = d.export(g, path(k), params)
        with d.install(engine, exported):
            if not torch.equal(probe(), active):
                raise ValueError("Reload disagreed with intervention")
        if not torch.equal(probe(), before):
            raise ValueError("Failed activation rollback")
        data = {
            "losses": losses,
            "batches": digest(batches),
            "sha256": checksum(path(k)),
            "bytes": path(k).stat().st_size,
            "before": [summary(x) for x in before],
            "active": [summary(x) for x in active],
        }
    validate(k, data)
    write(marker(k), {"spec": cfg, "data": data, "digest": digest(data)})
    print(k, "exported", data["bytes"], "bytes", flush=True)


def validate(k, data):
    if (
        data["bytes"] != path(k).stat().st_size
        or data["sha256"] != checksum(path(k))
        or len(data["losses"]) != lessons.STEPS
        or any(not math.isfinite(x) or x < 0 for x in data["losses"])
    ):
        raise ValueError("Invalid adapter")
    for key in ("before", "active"):
        if len(data[key]) != 2:
            raise ValueError("Missing replication")
        for part in data[key]:
            if len(part) != 2 or any(
                not 0 <= r["both"] <= 16
                or len(r["margin"]) != 16
                or not all(map(math.isfinite, r["margin"]))
                for r in part
            ):
                raise ValueError("Unexpected contrast")


def checked(k):
    doc = read(marker(k))
    if doc["spec"] != spec(k) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Different training record")
    validate(k, doc["data"])
    return doc["data"]


def jobs():
    from campaign import Work

    for k in ARMS:
        yield Work(
            "state-fit-" + k,
            marker(k),
            ("./torch-run", "state_fit.py", k),
            (
                n.b.DONE,
                d.s.strong.DONE,
                n.e.marker("teacher", "deliberating"),
                live.INPUTS,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    run(parser.parse_args().arm)
