"""Teach two physical cuts by adjusting their common Q3_K scale fields."""

import math
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path

import dense_contrast as d
from binding_portable import checksum
from skills_probe import digest
from width_study import read

r, q, c, p = d.r, d.q, d.c, d.f.p
native = r.anchor.native
CUTS = (p.CONDITIONAL, p.LOCAL)
ROOT = p.ROOT / "common-scales"
STEPS, CHECKS, RATE, LIMIT = 32, 6, 0.006, 0.15
N, B, H = 26, p.f.GROUPS - p.f.DROP, p.f.HIDDEN
SKILLS = ("tools", "puzzles", *native.SKILLS)


def marker(k):
    if k not in CUTS:
        raise ValueError("Invalid cut")
    return ROOT / (k + ".json")


def storage(k):
    return marker(k).with_suffix(".pt")


def groups():
    masks = p.files()["layers"]
    retained = {
        k: [
            [j for j in range(p.f.GROUPS) if j not in row["scores"][k]["drop"]]
            for row in masks
        ]
        for k in CUTS
    }
    common = [sorted(set(a) & set(b)) for a, b in zip(*retained.values(), strict=True)]
    if (
        len(common) != N
        or sum(map(len, common)) != 549
        or any(len(w) != B for x in retained.values() for w in x)
    ):
        raise ValueError("Changed overlap")
    return {
        k: [
            [all_ids.index(j) for j in subset]
            for all_ids, subset in zip(layout, common, strict=True)
        ]
        for k, layout in retained.items()
    }


def lessons(rebuild=False):
    accepted = native.checked()
    src = native.replace(q.fit.opening.checked(rebuild), accepted, r.anchor.DIAGNOSTICS)
    (train, held) = d.lessons(rebuild)
    sets = []
    for part, steps in enumerate((train, held)):
        packed = [dict(zip(r.SLOTS, step, strict=True)) for step in steps]
        for name, start in native.SKILLS.items():
            all_ids = sorted(accepted[name])
            if name == "arithmetic":
                ids = all_ids[-CHECKS:] if part else all_ids[:STEPS]
                slots = range(len(steps))
            else:
                ids = all_ids[-2:] if part else all_ids[:6]
                slots = (1, 4) if part else range(4, STEPS, 5)
            for slot, j in zip(slots, ids, strict=True):
                packed[slot][name] = src[j][1][start : start + 2]
        sets.append(packed)
    keys = [
        {tuple(x) for step in sample for group in step.values() for x, _ in group}
        for sample in sets
    ]
    (qs, _, prompts), _, _ = c.h.dataset()
    tests = {tuple(prompts[c.h.live.DIRECT, z.prompt]) for z in qs}
    if (
        keys[0] & keys[1]
        or (keys[0] | keys[1]) & tests
        or list(map(len, sets)) != [STEPS, CHECKS]
    ):
        raise ValueError("Calibration overlap")
    return sets


def config(k):
    marker(k)
    return {
        "program": checksum(Path(__file__)),
        "source": c.setup()["reference"],
        "layout": k,
        "compact": read(p.DONE)["digest"],
        "groups": digest(groups()),
        "pairs": digest(lessons()),
        "rate": RATE,
        "limit": LIMIT,
        "steps": STEPS,
        "seed": q.m.SEED,
    }


def sample_positions(n):
    if n < 1:
        raise ValueError("Empty reply")
    return list(range(n)) if n <= 16 else [j * (n - 1) // 15 for j in range(16)]


def pack(engine, group):
    x, y = q.pack(engine, group)
    pos = []
    offset = 0
    for _, answer in group:
        pos.extend(offset + t for t in sample_positions(len(answer)))
        offset += len(answer)
    if y.shape != (3, offset):
        raise ValueError("Reply positions changed")
    return x, y[:, pos]


def prepare(gg, engine, sets):
    import torch
    import torch.nn.functional as F

    factors = r.factors(gg, c.TOOL, {"widths": [q.m.WIDTH] * N})
    batches = []
    with torch.no_grad():
        for batchset in sets:
            out = []
            for step in batchset:
                rec = {}
                for name, group in step.items():
                    batch = pack(engine, group)
                    with (
                        q.fit.attach(engine, r.anchor.SITES, factors)
                        if name in r.SLOTS
                        else nullcontext()
                    ):
                        logp = F.log_softmax(q.forward(engine, batch), -1)
                    rec[name] = (batch, logp.cpu())
                out.append(rec)
            batches.append(out)
            print("Reference batches", len(out), flush=True)
    return batches


def pieces(tensor):
    """Decode integer products separately so scale rounding matches the GGUF reader."""
    import gguf
    import torch

    raw = tensor.data.copy().reshape(H, B, p.f.PACKED)
    if tensor.tensor_type.name != "Q3_K" or p.f.PACKED != 110:
        raise ValueError("Expected a Q3_K down matrix")
    values = raw[:, :, 108:].view("<f2").reshape(H, B)
    scales = torch.from_numpy(values.copy()).float().cuda()
    values[:] = 1
    codes = torch.from_numpy(
        gguf.dequantize(raw.reshape(H, -1), tensor.tensor_type)
    ).cuda()
    coeff = codes.to(torch.int16)
    if not torch.equal(coeff.float(), codes):
        raise ValueError("Nonintegral Q3 product")
    return coeff.reshape(H, B, 256), scales


def matrix(coef, base, gain, dtype):
    """Use the exact FP16 scale in forward and a straight-through derivative."""
    x = base * gain
    rounded = x + (x.half().float() - x).detach()
    return (coef * rounded.unsqueeze(-1)).flatten(1).to(dtype)


def layer_name(i):
    return q.m.base.b.f.o.names(i)[2]


def decode(engine, book):
    import torch

    records = []
    for i, layer in enumerate(q.core.layers_of(engine)):
        down = layer.mlp.down_proj
        coef, base = pieces(book[layer_name(i)])
        check = matrix(coef, base, 1, down.weight.dtype)
        if down.bias is not None or not torch.equal(check, down.weight):
            raise ValueError("Unchanged scale failed to replay")
        records.append((coef, base))
    if len(records) != N:
        raise ValueError("Layer count mismatch")
    return records


@contextmanager
def intervention(engine, records, gains):
    import torch
    import torch.nn.functional as F

    class Edited(torch.nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.idx = idx

        def forward(self, x):
            return F.linear(x, matrix(*records[self.idx], gains[self.idx], x.dtype))

    stored = []
    try:
        for idx, (layer, _) in enumerate(
            zip(q.core.layers_of(engine), records, strict=True)
        ):
            stored.append((layer.mlp, layer.mlp.down_proj))
            layer.mlp.down_proj = Edited(idx)
        yield
    finally:
        for layer, original in stored:
            layer.down_proj = original


def average(vec, who, count):
    weights = who.bincount()
    if len(weights) != count or weights.min() < 1:
        raise ValueError("Missing example")
    return (vec / weights[who]).sum() / count


def loss(engine, item, observe=False):
    import torch.nn.functional as F

    batch, stored = item
    x, (who, _, labels) = batch
    donor = stored.to(x.device)
    student = F.log_softmax(q.forward(engine, batch), -1)
    kl = average((donor.exp() * (donor - student)).sum(-1), who, len(x))
    ce = average(F.nll_loss(student, labels, reduction="none"), who, len(x))
    total = 0.75 * kl + 0.25 * ce
    if not observe:
        return total
    top = student.argmax(-1)
    return [
        float(kl),
        float(ce),
        len(top),
        int(top.eq(donor.argmax(-1)).sum()),
        int(top.eq(labels).sum()),
    ], top.tolist()


def evaluate(engine, checks):
    import torch

    summary = {k: [] for k in SKILLS}
    predictions = []
    with torch.no_grad():
        for step in checks:
            for skill, example in step.items():
                values, ids = loss(engine, example, True)
                summary[skill].append(values)
                predictions.append(ids)
    return {"scores": summary, "predictions": digest(predictions)}


def mask(k, device="cuda"):
    import torch

    active = torch.zeros(N, 1, B, device=device, dtype=torch.bool)
    for i, ids in enumerate(groups()[k]):
        active[i, 0, ids] = True
    return active


def teach(engine, records, k, train):
    import torch

    gains = torch.nn.Parameter(torch.ones((N, H, B), device="cuda"))
    enabled = mask(k)
    optimizer = torch.optim.Adam([gains], lr=RATE, fused=True)
    history = []
    with intervention(engine, records, gains):
        for idx, step in enumerate(train, 1):
            optimizer.zero_grad(set_to_none=True)
            values = []
            for name, example in step.items():
                term = loss(engine, example)
                weight = 0.25 if name in r.SLOTS else 0.5 / (len(step) - len(r.SLOTS))
                (weight * term).backward()
                values.append(float(term.detach()) * weight)
                del term
            gains.grad.masked_fill_(~enabled, 0)
            norm = torch.nn.utils.clip_grad_norm_([gains], 1, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                gains.clamp_(1 - LIMIT, 1 + LIMIT)
            history.append([sum(values), float(norm)])
            if idx == 1 or idx % 4 == 0:
                print("Shared scales", k, idx, history[-1], flush=True)
    return gains.detach(), history


def verify_scores(record):
    if set(record["scores"]) != set(SKILLS) or len(record["predictions"]) != 64:
        raise ValueError("Missing scores")
    for key, items in record["scores"].items():
        if len(items) != (2 if key == "ordering" else CHECKS) or any(
            not (
                -1e-5 <= kl < math.inf
                and 0 <= ce < math.inf
                and n > 0
                and 0 <= same <= n
                and 0 <= hits <= n
            )
            for kl, ce, n, same, hits in items
        ):
            raise ValueError("Invalid held measurements")


def checked(k, file=None):
    study = c.load(file or marker(k), config(k))
    if (
        checksum(storage(k)) != study["gain"]
        or len(study["history"]) != STEPS
        or not all(0 < x < math.inf and 0 < y < math.inf for x, y in study["history"])
    ):
        raise ValueError("Changed field or fit")
    verify_scores(study["start"])
    verify_scores(study["end"])
    return study


def main(k):
    import torch

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    ROOT.mkdir(exist_ok=True, parents=True)
    sets = lessons(True)
    if digest(sets) != cfg["pairs"]:
        raise ValueError("Unverified lessons")
    torch.manual_seed(q.m.SEED)
    gg, engine = d.load_parent()
    fp = q.m.base.fingerprint(engine.model)
    train, held = prepare(gg, engine, sets)
    book = q.m.base.decode(gg, p.paths(k)[0], p.verify(k)["model"])
    with r.trade.b.f.apply(engine, book, [], sites=[]):
        records = decode(engine, book)
        start = evaluate(engine, held)
        gains, history = teach(engine, records, k, train)
        if (
            not torch.isfinite(gains).all()
            or (gains[~mask(k).expand_as(gains)] != 1).any()
        ):
            raise ValueError("Invalid shared edit")
        with intervention(engine, records, gains):
            end = evaluate(engine, held)
        if evaluate(engine, held) != start:
            raise ValueError("Changed bare responses")
    if fp != q.m.base.fingerprint(engine.model) or cfg != config(k):
        raise ValueError("Original deployment changed")
    p.verify(k)
    temp = storage(k).with_suffix(".partial")
    torch.save(gains.cpu(), temp)
    temp.replace(storage(k))
    data = {
        "start": start,
        "end": end,
        "gain": checksum(storage(k)),
        "history": history,
    }
    c.save(marker(k), cfg, data, lambda path: checked(k, path))
    print("Verified shared scales and rollback", k, flush=True)


def job(k):
    from campaign import Work

    return Work(
        "common-scale-" + k,
        marker(k),
        ("./torch-run", "dense_scale_train.py", k),
        (native.DONE, p.DONE, d.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main(*sys.argv[1:])
