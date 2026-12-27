"""A local linear fit to the teacher's preference for an operation over its alternatives."""

import argparse
import math
import random
from itertools import combinations

from binding import FORMS, ROOT, source
from binding_forms import rendered
from binding_probe import DEPTH, HEADS, SELECT, STEP, gated
from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint
from infer import path_for
from inquiry import cases, curriculum, write
from loop_tasks import puzzles
from operands import ROOT as OPERANDS
from operands import digit_ids, protocol, questions, training
from route_transfer import load_checked
from skills_probe import LAB, digest
from subtraction import tasks
from transfer import batch, encode
from width_study import SEEDS, read

RIDGE = 0.1
PRIOR = 0.25
PROTECT = 4.0
LIMIT = math.sqrt(SELECT) * STEP
FIXED = 6.0
SIZE = 16
KINDS = ("inventory", "route", "archive")


def contrasts(qs):
    """Six directed comparisons for each triple. Reverse each comparison immediately."""
    if len(qs) % 6:
        raise ValueError("Incomplete panels")
    for offset in range(0, len(qs), 6):
        for variant in (0, 1):
            for i, j in combinations(range(3), 2):
                a, b = offset + 2 * i + variant, offset + 2 * j + variant
                x, y = qs[a].answer, qs[b].answer
                if len(x) != 2 or len(y) != 2 or x == y:
                    raise ValueError("Expected distinct two-digit candidates")
                pos = int(x[0] == y[0])
                u, v = int(x[pos]), int(y[pos])
                yield a, pos, u, v
                yield b, pos, v, u


def anchors():
    rng = random.Random(57342)
    # Preserve arithmetic on 32 whole families, 12 route pairs per distance and
    # the model's scores for both lookups and grounded answers in the training archive.
    routes = puzzles("fit")
    by_kind = curriculum(cases("fit"))
    return {
        "inventory": [training(q) for q in tasks("fit")[:128]],
        "route": [
            training(q)
            for start in range(0, len(routes), 320)
            for q in routes[start : start + 24]
        ],
        "archive": [
            {k: q[k] for k in ("system", "user", "gold")}
            for kind in ("search1", "search2", "answer")
            for q in rng.sample([q for q in by_kind if q["kind"] == kind], 32)
        ],
    }


def teaching():
    record = read(OPERANDS / "teacher/fit.json")
    qs = questions("fit")
    if (
        record["protocol"] != protocol("fit")
        or record["teacher"] != path_for("teacher").name
        or [r["uid"] for r in record["rows"]] != [q.uid for q in qs]
    ):
        raise ValueError("Wrong teacher mapping")
    values = []
    for i, j, a, b in contrasts(qs):
        row = record["rows"][i]["scores"][j]
        values.append(row[a] - row[b])
    if len(values) != 768 or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("Unexpected teacher signals for this frozen panel")
    return record, values


def identity(seed, varied=False):
    return {
        **({"templates": digest(rendered())} if varied else {}),
        "seed": seed,
        "source": read(LAB / source(seed) / "export.json")["digest"],
        "teacher": digest(teaching()[0]),
        "anchors": digest(anchors()),
        "replicate": protocol("replicate"),
        "ridge": RIDGE,
        "prior": PRIOR,
        "preserve": PROTECT,
        "limit": LIMIT,
        "fixed": FIXED,
        "batch": SIZE,
        "version": 1,
    }


def examples(tok, split, device="cuda"):
    import torch

    qs = rendered() if split == "varied" else questions(split)
    digits = digit_ids(tok)
    encoded = [encode(tok, training(q)) for q in qs]
    rows = list(contrasts(qs))
    runs = []
    for j in range(0, len(rows), SIZE):
        pairs = []
        wanted, other = [], []
        for i, pos, a, b in rows[j : j + SIZE]:
            x, y = encoded[i]
            if y[1:3] != [digits[int(d)] for d in qs[i].answer] or len(y) != 4:
                raise RuntimeError("Wrong compared digit")
            pairs.append((x + y[: 1 + pos], [digits[a]]))
            wanted.append(digits[a])
            other.append(digits[b])
        tokens, (idx, loc, gold) = batch(pairs, tok.pad_token_id, device)
        if gold.tolist() != wanted:
            raise ValueError("Misaligned labels")
        runs.append((tokens, idx, loc, gold, torch.tensor(other, device=device)))
    return runs


def guard_batches(tok, rows, device="cuda"):
    chunks = []
    for start in range(0, len(rows), 8):
        inputs = []
        for item in rows[start : start + 8]:
            x, y = encode(tok, item)
            inputs.append((x, y[:-1]))
        tokens, (idx, loc, gold) = batch(inputs, tok.pad_token_id, device)
        chunks.append((tokens, idx, loc, gold, None))
    return chunks


def values(engine, b):
    import torch
    import torch.nn.functional as F

    tokens, idx, loc, gold, alternative = b
    hidden = backbone_of(engine)(input_ids=tokens, use_cache=False).last_hidden_state
    logits = engine.model.lm_head(hidden[idx, loc]).float()
    if alternative is not None:
        return logits[idx, gold] - logits[idx, alternative]
    ll = -F.cross_entropy(logits, gold, reduction="none")
    return torch.zeros(len(tokens), device=ll.device).index_add_(
        0, idx, ll
    ) / idx.bincount(minlength=len(tokens))


def jacobian(engine, chunks):
    import torch

    scores, rows = [], []
    for b in chunks:
        scales = torch.ones(
            DEPTH, len(b[0]), HEADS, device=b[0].device, requires_grad=True
        )
        with gated(layers_of(engine), scales):
            score = values(engine, b)
            (grad,) = torch.autograd.grad(score.sum(), scales)
        scores.append(score.detach())
        rows.append(grad.detach().permute(1, 0, 2).flatten(1))
    return torch.cat(scores).cpu().double(), torch.cat(rows).cpu().double()


def goal_vectors(teacher):
    import torch

    # Move all six comparisons together, preserving the instruction and direction.
    if teacher.ndim != 1 or teacher.numel() != 768:
        raise ValueError("Missing teacher contrasts")
    indices = torch.randperm(128, generator=torch.Generator().manual_seed(83029))
    order = torch.empty_like(indices)
    order[indices] = indices.roll(1)
    return {
        "paired": teacher,
        "constant": torch.full_like(teacher, FIXED),
        "relabel": teacher.reshape(-1, 6)[order].flatten(),
        "plain": teacher,
        "unlocked": teacher,
    }


def split_pairs(matrix, targets):
    return tuple(
        (a + b) * 0.5
        for a, b in ((matrix[::2], matrix[1::2]), (targets[::2], targets[1::2]))
    ), tuple(
        (a - b) * 0.5
        for a, b in ((matrix[::2], matrix[1::2]), (targets[::2], targets[1::2]))
    )


def fit(derivatives, deficit, guards, prior=PRIOR):
    import torch

    x, y = derivatives.double(), deficit.double()
    if (
        x.ndim != 2
        or len(x) % 2
        or y.shape != (len(x),)
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("Incomplete or invalid paired sensitivity")
    (match, target), (bias, offset) = split_pairs(x, y)
    system = match.T @ match + prior * (bias.T @ bias)
    rhs = match.T @ target + prior * (bias.T @ offset)
    scale = system.diagonal().mean()
    if not scale > 0:
        raise ValueError("No identifiable response")
    system.diagonal().add_(scale * RIDGE)
    for a in guards:
        # Equal average diagonal contribution for each protected skill.
        a = a.double()
        if a.ndim != 2 or a.shape[1] != x.shape[1] or not torch.isfinite(a).all():
            raise ValueError("Bad guard")
        a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-8)
        g = a.T @ a
        if not g.diagonal().mean() > 0:
            raise ValueError("No measurable anchor")
        system.add_(g * (PROTECT * scale / g.diagonal().mean()))
    delta = torch.linalg.solve(system, rhs)
    if not torch.isfinite(delta).all() or not delta.norm() > 1e-10:
        raise ValueError("Unusable direction")
    delta = delta * (LIMIT / delta.norm())
    if delta.abs().max() >= 1:
        raise ValueError("Excessive gain")
    return delta


def measures(vals):
    a = vals.view(-1, 3, 2)
    return {
        "gap": a.mean(2).mean(0).tolist(),
        "both": (a > 0).all(2).sum(0).tolist(),
        "all": int((a > 0).all(2).all(1).sum()),
    }


def replicate(engine, fingerprint):
    import torch

    batches = examples(engine.tok, "replicate")
    scores = torch.cat([values(engine, b) for b in batches]).cpu()
    return {
        "digest": fingerprint,
        "scores": scores.tolist(),
        "summary": measures(scores),
    }


def job(seed, varied=False):
    from campaign import Work

    return Work(
        f"forms-scan-{seed}" if varied else f"margin-scan-{seed}",
        ROOT / str(seed) / ("forms.json" if varied else "margins.json"),
        (
            "./torch-run",
            "binding_margin.py",
            str(seed),
            *(("--varied",) if varied else ()),
        ),
        (ROOT / str(seed) / "scan.json", OPERANDS / "teacher/fit.json"),
    )


def run(seed, varied=False):
    import torch

    engine, fp = load_checked(source(seed))
    engine.model.requires_grad_(False)
    meta = identity(seed, varied)
    if meta["source"] != fp:
        raise ValueError("Wrong source")
    teacher = torch.tensor(teaching()[1], dtype=torch.float64)
    train = examples(engine.tok, "varied" if varied else "fit")
    replay = examples(engine.tok, "replicate")
    start, j = jacobian(engine, train)
    print("Discovery", measures(start), flush=True)
    guards = {}
    for k, rows in anchors().items():
        _, g = jacobian(engine, guard_batches(engine.tok, rows))
        guards[k] = g
        print(k, len(g), float(g.norm()), flush=True)

    def verify():
        return torch.cat([values(engine, b) for b in replay]).cpu()

    results = {}
    with torch.no_grad():
        before = verify()
        goals = goal_vectors(teacher)
        if varied:
            goals = {
                a: goals[b]
                for a, b in zip(FORMS, ("paired", "constant", "relabel"), strict=True)
            }
        for arm in goals:
            delta = fit(
                j,
                (goals[arm] - start).clamp_min(0),
                [] if arm == "unlocked" else guards.values(),
                1.0 if arm == "plain" else PRIOR,
            )
            scales = (delta.view(DEPTH, HEADS) + 1).float()
            with gated(layers_of(engine), scales[:, None, :].cuda()):
                measured = verify()
            if not torch.equal(verify(), before):
                raise RuntimeError("Margin rollback failed")
            results[arm] = {
                "scales": scales.tolist(),
                "norm": float(delta.norm()),
                "expected": measures(start + j @ delta),
                "actual": measures(measured),
                "anchor_rms": {
                    k: float((g @ delta).square().mean().sqrt())
                    for k, g in guards.items()
                },
            }
            print(arm, results[arm]["actual"], flush=True)
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Weight rollback failed")
    write(
        ROOT / str(seed) / ("forms.json" if varied else "margins.json"),
        {
            "meta": meta,
            "start": measures(start),
            "teacher": measures(teacher),
            "baseline": measures(before),
            "arms": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--varied", action="store_true")
    args = p.parse_args()
    run(args.seed, args.varied)
