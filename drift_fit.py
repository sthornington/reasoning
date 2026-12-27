"""Correct a narrow model's output projections on the states it actually visits."""

import math

import trace_width as w
from capped_answers import END
from core_calibration import packed
from core_fit import backbone_of, layers_of, ntext, remember, restore
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from rolling_tasks import KINDS, panel
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import read

BASE = "mixed_3072"
SOURCE = w.name(BASE)
DEST = w.BASE / "drift"
ARMS = {"local": "Local function", "aligned": "Reference states"}
RIDGE = 0.1
SCALE = 0.5
SEEDS = (871254, 871255)


def name(arm):
    if arm not in ARMS:
        raise ValueError("Unknown correction")
    return "drift_3072_" + arm


def done(arm):
    return DEST / (name(arm) + ".json")


def examples():
    return [
        q
        for seed in SEEDS
        for family in [panel(seed, "eval", dict.fromkeys(KINDS, 4))]
        for k in KINDS
        for q in [p for p in family if p.domain == k][:8]
    ]


def spec():
    saved = w.validate(BASE)
    return {
        "version": 1,
        "source": read(w.done(BASE))["model"],
        "reference": w.spec()["source"],
        "calibration": w.spec(),
        "positions": saved["positions"],
        "ridge": RIDGE,
        "scale": SCALE,
        "parameters": saved["parameters"],
        "evaluation": digest(examples()),
        "end": END,
    }


def calibration(parent, info):
    """A single right-padded pass lets each layer see all fitted predecessors."""
    import torch

    rows = packed(parent.tok, "fit", 32).tolist()
    importance = [[1.0] * len(x) for x in rows]
    count = 0
    for prompts, generated in w.generate(parent, "fit"):
        for question, extra in zip(prompts, generated, strict=True):
            n = len(extra)
            if n > len(question):
                raise ValueError("Unmatched working length")
            rows.append(question + extra)
            importance.append([0.0] * (len(question) - n) + [0.5] * (2 * n))
            count += n
    if count != info["positions"] or len(rows) != 160:
        raise ValueError("Changed calibration positions")
    width = max(map(len, rows))
    ids = torch.tensor(
        [x + [parent.tok.pad_token_id] * (width - len(x)) for x in rows], device="cuda"
    )
    weights = torch.tensor(
        [v + [0.0] * (width - len(v)) for v in importance], device="cuda"
    )
    if ids.shape != weights.shape or weights.sum().item() != 8192 + count:
        raise ValueError("Unequal weights")
    return ids, weights


def solve(features, error, weights, ridge=RIDGE):
    """Fit weighted residuals in float32 with a scale-aware diagonal penalty."""
    import torch

    if (
        features.ndim != 2
        or error.ndim != 2
        or len(features) != len(error)
        or weights.shape != (len(error),)
        or not torch.all(weights > 0)
        or not ridge > 0
    ):
        raise ValueError("Invalid regression")
    scale = weights.sqrt()[:, None]
    x = features.float() * scale
    y = error.float() * scale
    normal = x.T @ x
    diag = normal.diagonal()
    diag.add_(diag.clamp_min(0.01 * diag.mean()) * ridge + 1e-10)
    response = x.T @ y
    delta = torch.cholesky_solve(response, torch.linalg.cholesky(normal)).T.contiguous()
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite residual")
    return delta


def forward(engine, ids, callback):
    handles = []
    try:
        for i, layer in enumerate(layers_of(engine)):

            def visit(module, args, out, i=i):
                return callback(i, module, args[0], out)

            handles.append(layer.mlp.register_forward_hook(visit))
        backbone_of(engine)(input_ids=ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()


def refit(parent, small, ids, weights):
    """Compute both edits from the same initial file without changing it in place."""
    import torch.nn.functional as F

    mask = weights > 0
    mass = weights[mask]
    desired = []

    def save(i, module, x, out):
        if len(desired) != i:
            raise ValueError("Unexpected layer order")
        desired.append(out[mask])

    forward(parent, ids, save)

    edits = {}
    for arm in ARMS:
        result = []
        diagnostics = []

        def change(i, module, x, out, arm=arm, result=result, diagnostics=diagnostics):
            if i != len(result):
                raise ValueError("Out of order")
            hidden = module.act_fn(module.gate_proj(x)) * module.up_proj(x)
            full = layers_of(parent)[i].mlp
            local = full(x[mask])
            target = local if arm == "local" else desired[i]
            current = out[mask].float()
            error = target.float() - current
            delta = solve(hidden[mask], error, mass)
            old = module.down_proj.weight
            updated = (old.float() + SCALE * delta).to(old.dtype)
            new = F.linear(hidden, updated)
            result.append(
                (
                    module.gate_proj.weight.detach(),
                    module.up_proj.weight.detach(),
                    updated,
                )
            )

            def rms(v):
                return float(
                    ((v.float().square().mean(1) * mass).sum() / mass.sum()).sqrt()
                )

            diagnostics.append(
                [
                    rms(local.float() - desired[i].float()),
                    rms(error),
                    rms(target.float() - new[mask].float()),
                ]
            )
            print(arm, i, "drift, before, after", diagnostics[-1], flush=True)
            return new

        forward(small, ids, change)
        edits[arm] = (result, diagnostics)
    return edits


def candidate_batches(parent, panels, device="cuda"):
    """Index the response positions only. Compare the complete strings including EOS."""
    import torch

    if (
        parent.tok.eos_token_id != 2
        or parent.tok.encode("[/THINK]Response:", add_special_tokens=False) != END
    ):
        raise ValueError("Changed response encoding")
    prompts = [x + y + END for a, b in panels for x, y in zip(a, b, strict=True)]
    answers = [
        parent.tok.encode(q.answer, add_special_tokens=False) + [2] for q in examples()
    ]
    if len(prompts) != len(answers) or len(prompts) % 2:
        raise ValueError("Incomplete forced panel")
    items = []
    for i, p in enumerate(prompts):
        for j in (i, i ^ 1):
            ids = answers[j]
            if len(ids) < 2 or 2 in ids[:-1]:
                raise ValueError("Bad response")
            items.append((p + ids[:-1], len(p) - 1, ids))
    batches = []
    for i in range(0, len(items), 16):
        batch = items[i : i + 16]
        size = max(len(r[0]) for r in batch)
        tokens = [x + [parent.tok.pad_token_id] * (size - len(x)) for x, _, _ in batch]
        queries = [
            (j, t + k, v) for j, (_, t, y) in enumerate(batch) for k, v in enumerate(y)
        ]
        batches.append(
            (
                torch.tensor(tokens, device=device),
                torch.tensor(queries, device=device).T,
                [len(y) for _, _, y in batch],
            )
        )
    return batches


def decisions(engine, batches):
    """Positive indicates a preference for the question's own answer over its mate."""
    import torch

    scores = []
    for tokens, (batch, position, truth), lengths in batches:
        h = backbone_of(engine)(input_ids=tokens, use_cache=False).last_hidden_state
        logits = engine.model.lm_head(h[batch, position]).float()
        logp = logits.log_softmax(-1).gather(1, truth[:, None]).flatten()
        scores.extend(torch.stack([v.sum() for v in logp.split(lengths)]).tolist())
    return [a - b for a, b in zip(scores[::2], scores[1::2], strict=True)]


def check_data(meta, arm, info):
    if (
        meta["spec"] != info
        or meta["arm"] != arm
        or len(meta["layers"]) != 26
        or any(
            len(t) != 3 or not all(0 <= x and math.isfinite(x) for x in t)
            for t in meta["layers"]
        )
    ):
        raise ValueError("Bad layer corrections")
    if set(meta["effects"]) != {"initial", *w.BLOCKS} or set(meta["decisions"]) != {
        "reference",
        "initial",
        "all",
    }:
        raise ValueError("Missing intervention")
    for rows in meta["effects"].values():
        if len(rows) != 64 or any(
            len(x) != 2 or not all(0 <= v <= 1.0001 for v in x) for x in rows
        ):
            raise ValueError("Invalid distance")
    for values in meta["decisions"].values():
        if len(values) != 64 or not all(math.isfinite(x) for x in values):
            raise ValueError("Invalid forced answers")


def validate(arm):
    folder = LAB / name(arm)
    data = read(folder / "correction.json")
    manifest = read(folder / "export.json")
    info = spec()
    check_data(data, arm, info)
    if (
        manifest["parameters"] != info["parameters"]
        or manifest["digest"] == info["source"]
        or read(done(arm)) != {"model": manifest["digest"], "meta": digest(data)}
    ):
        raise ValueError("Changed saved correction")
    return data


def build():
    import torch

    info = spec()
    parent, pfp = load_checked(w.PARENT)
    small, sfp = load_checked(SOURCE)
    if (pfp, sfp) != (info["reference"], info["source"]) or len(layers_of(small)) != 26:
        raise ValueError("Wrong starting point")
    with torch.inference_mode():
        ids, weights = calibration(parent, info)
        edits = refit(parent, small, ids, weights)
        del ids, weights
        panels = list(w.generate(parent, "replicate", items=examples()))
        if any(not extra for a, b in panels for extra in b):
            raise ValueError("Empty evaluation prefix")
        tests = [w.encode(parent.tok, a, b) for a, b in panels]
        choices = candidate_batches(parent, panels)
        reference = w.probs(parent, tests)
        initial = w.probs(small, tests)
        base_decisions = {
            "reference": decisions(parent, choices),
            "initial": decisions(small, choices),
        }
        original = remember(small)
        if fingerprint(small.model) != sfp or fingerprint(parent.model) != pfp:
            raise ValueError("Unexpected training write")
        for arm, (edit, stats) in edits.items():
            if done(arm).exists():
                validate(arm)
                continue
            changes = {"initial": w.dist(reference, initial)}
            for region, sites in w.BLOCKS.items():
                with w.patch(small, edit, sites):
                    observed = w.probs(small, tests)
                    changes[region] = w.dist(reference, observed)
                    if region == "all":
                        fitted = decisions(small, choices)
            if not torch.equal(initial, w.probs(small, tests)):
                raise ValueError("Failed activation rollback")
            meta = {
                "arm": arm,
                "spec": info,
                "layers": stats,
                "effects": changes,
                "decisions": {**base_decisions, "all": fitted},
            }
            check_data(meta, arm, info)

            def verify(engine, observed=observed, fitted=fitted):
                if (
                    ntext(engine) != info["parameters"]
                    or not torch.equal(observed, w.probs(engine, tests))
                    or decisions(engine, choices) != fitted
                ):
                    raise ValueError("Physical edit disagrees with intervention")

            folder = LAB / name(arm)
            tmp = folder.with_suffix(".partial")
            try:
                restore(small, edit)
                verify(small)
                if not folder.exists():
                    tmp.mkdir(exist_ok=True)
                    store(small, tmp)
                    write(tmp / "correction.json", meta)
                    tmp.rename(folder)
                if (
                    read(folder / "correction.json") != meta
                    or fingerprint(small.model)
                    != read(folder / "export.json")["digest"]
                ):
                    raise ValueError("Mismatched export")
            finally:
                restore(small, original)
            if (
                fingerprint(small.model) != sfp
                or not torch.equal(initial, w.probs(small, tests))
                or decisions(small, choices) != base_decisions["initial"]
            ):
                raise ValueError("Weight rollback changed source")
            reloaded, fp = load_checked(name(arm))
            verify(reloaded)
            del reloaded
            write(done(arm), {"model": fp, "meta": digest(meta)})
            validate(arm)
            print("Verified", arm, flush=True)
        write(DEST / "complete.json", {arm: read(done(arm)) for arm in ARMS})


def job():
    from campaign import Work

    return Work(
        "drift-fit",
        DEST / "complete.json",
        ("./torch-run", "drift_fit.py"),
        (w.done(BASE),),
    )


if __name__ == "__main__":
    build()
