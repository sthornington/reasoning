"""Test a single contrast direction by a finite swap before using it to teach."""

import math
from pathlib import Path

import dense_route_trial as u
import rule_pair_distill as r
from binding_portable import checksum
from skills_probe import digest
from width_study import read

q, f, c = r.q, u.f, u.c
SITE = 20
PAIRS = ((0, 1), (6, 7), (3, 5), (9, 11), (2, 8), (4, 10))
CATEGORIES = ("source", "stop", "verdict", "logic", "riddle")
ROOT = f.ROOT / "contrast"
DONE = ROOT / "interventions.json"
BANK = ROOT / "directions.pt"
STEPS, CHECKS = 32, 6


def lessons(full=False):
    batches = r.schedule(r.anchor.material(full)[0])
    held = set(map(tuple, u.n.inputs()))
    if any(tuple(x) in held for part in batches for s in part for g in s for x, _ in g):
        raise ValueError("A training or diagnostic prompt occurs in the replay panel")
    return batches


def config():
    return {
        "code": checksum(Path(__file__)),
        "tasks": checksum(Path(r.__file__)),
        "data": digest(lessons()),
        "study": read(u.DONE)["digest"],
        "source": c.setup()["reference"]["model"],
        "adapter": c.setup()["reference"]["adapter"],
        "site": SITE,
        "seed": q.m.SEED,
    }


def pairs(group, kind):
    if kind == "puzzles":
        out = [(i, j, k) for i, _, j, _, k, _ in r.align(group, kind)]
    elif kind == "tools" and len(group) == 12:
        out = [(i, j, 0) for i, j in PAIRS]
    else:
        raise ValueError("Unknown task")
    if sorted(j for i, k, _ in out for j in (i, k)) != list(range(len(group))):
        raise ValueError("Each prompt must be used exactly once")
    rows = []
    for i, j, k in out:
        (x, a), (y, b) = group[i], group[j]
        if x == y or a[:k] != b[:k] or a[k] == b[k]:
            raise ValueError("No valid shared prefix")
        rows.append((i, len(x) + k - 1, j, len(y) + k - 1, a[k], b[k]))
    return rows


def contrast(logits, index):
    i, j, a, b = index[0], index[2], index[4], index[5]
    return (logits[i, a] - logits[i, b]) - (logits[j, a] - logits[j, b])


def axes(gradient, index, generator):
    import torch
    import torch.nn.functional as F

    i, j = index[0], index[2]
    axis = F.normalize(gradient[i].float() - gradient[j].float(), dim=-1)
    z = torch.randn(axis.shape, device=axis.device, generator=generator)
    control = F.normalize(z - (z * axis).sum(-1, keepdim=True) * axis, dim=-1)
    if not (
        torch.allclose(axis.norm(dim=-1), torch.ones_like(axis[:, 0]))
        and torch.allclose(control.norm(dim=-1), torch.ones_like(axis[:, 0]))
        and ((axis * control).sum(-1).abs() < 1e-5).all()
    ):
        raise ValueError("Degenerate directions")
    return axis, control


def move(states, index, displacement):
    i, p, j, t = index[:4]
    h = states.clone()
    h[i, p] = (states[i, p].float() - displacement).to(h)
    h[j, t] = (states[j, t].float() + displacement).to(h)
    return h


def passes(base, swap, control):
    return (base > 0) & (base - swap > 0.25) & (base - swap > abs(base - control))


def predict(engine, x, index, shift=None, grad=False):
    import torch

    layer = q.core.layers_of(engine)[SITE]
    seen = []
    i, p, j, t = index[:4]
    positions = torch.empty(len(x), device=x.device, dtype=torch.long)
    positions[i], positions[j] = p, t
    rows = torch.arange(len(x), device=x.device)

    def hook(module, args, result):
        h = result[0] if isinstance(result, tuple) else result
        if shift is not None:
            h = move(h, index, shift)
        if grad:
            h = h.detach().requires_grad_(True)
        seen.append(h)
        return (h, *result[1:]) if isinstance(result, tuple) else h

    with torch.set_grad_enabled(grad):
        if grad or shift is not None:
            with layer.register_forward_hook(hook):
                final = q.core.backbone_of(engine)(
                    input_ids=x, use_cache=False
                ).last_hidden_state
        else:
            final = q.core.backbone_of(engine)(
                input_ids=x, use_cache=False
            ).last_hidden_state
        logits = engine.model.lm_head(final[rows, positions]).float()
        margins = contrast(logits, index)
        if not grad:
            return margins
        (state,) = seen
        (gradient,) = torch.autograd.grad(margins.sum(), state)
        return (
            margins.detach(),
            state.detach()[rows, positions].float(),
            gradient[rows, positions],
        )


def probe(engine, group, kind, generator):
    import torch

    table = pairs(group, kind)
    prefixes = [None] * len(group)
    for i, p, j, t, a, b in table:
        for row, pos, label in ((i, p, a), (j, t, b)):
            x, y = group[row]
            prefixes[row] = ((x + y)[: pos + 1], [label])
    tokens, _ = q.pack(engine, prefixes)
    index = torch.tensor(table, device=tokens.device).T
    base, h, grad = predict(engine, tokens, index, grad=True)
    axis, ctrl = axes(grad, index, generator)
    delta = ((h[index[0]] - h[index[2]]) * axis).sum(-1)
    edit = axis * delta[:, None]
    zero = predict(engine, tokens, index, torch.zeros_like(edit))
    swap = predict(engine, tokens, index, edit)
    control = predict(engine, tokens, index, ctrl * delta[:, None])
    restore = predict(engine, tokens, index)
    if not torch.equal(base, zero) or not torch.equal(base, restore):
        raise ValueError("Replay changed after intervention")
    scores = torch.stack([base, swap, control, delta], dim=1)
    return scores.tolist(), axis.cpu()


def validate(rows):
    if len(rows) != STEPS + CHECKS or any(
        len(step) != 8
        or any(len(row) != 4 or not all(map(math.isfinite, row)) for row in step)
        for step in rows
    ):
        raise ValueError("Incomplete or invalid intervention")


def records(file=DONE):
    data = c.load(file, config())
    validate(data["scores"])
    if checksum(BANK) != data["sha256"]:
        raise ValueError("Changed directions")
    return data


def load_parent():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    if list(f.SITES) != r.anchor.SITES:
        raise ValueError("Changed adapter sites")
    gg = q.m.base.tensors.library()
    book = q.m.base.decode(gg, c.BASE, c.verify_source()["model"])
    engine, _ = q.m.load_deployed(gg, book)
    return gg, engine


def main():
    import torch

    if DONE.exists():
        return records()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    train, held = lessons(True)
    if digest((train, held)) != cfg["data"]:
        raise ValueError("Lessons changed")
    gg, engine = load_parent()
    prior = r.factors(gg, c.TOOL, {"widths": [q.m.WIDTH] * 26})
    gen = torch.Generator(device="cuda").manual_seed(q.m.SEED)
    before = q.m.base.fingerprint(engine.model)
    rows, targets = [], []
    with torch.no_grad(), q.fit.attach(engine, r.anchor.SITES, prior):
        for n, step in enumerate(train + held, 1):
            z = [probe(engine, g, k, gen) for k, g in zip(r.SLOTS, step, strict=True)]
            rows.append(z[0][0] + z[1][0])
            targets.append(torch.cat([a for _, a in z]))
            if n in (1, 8, 16, 24, 32, 38):
                print("Interventions", n, flush=True)
    validate(rows)
    if before != q.m.base.fingerprint(engine.model):
        raise ValueError("Donor weights changed")
    tmp = BANK.with_suffix(".partial")
    torch.save(torch.stack(targets), tmp)
    tmp.replace(BANK)
    c.save(DONE, cfg, {"scores": rows, "sha256": checksum(BANK)}, records)


def job():
    from campaign import Work

    return Work(
        "contrast-swap",
        DONE,
        ("./torch-run", "dense_contrast.py"),
        (u.DONE, r.anchor.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main()
