"""Rank a channel by the activation error it repairs beyond a common retained set."""

import math

ARMS = ("conditional", "permuted")
SIZE = 5120


def gains(down, gram, anchors, others, damping):
    """Exact individual reductions in damped squared output error given the anchors.

    For H = G + damping * diagonal_scale, the optimal readout using only
    coordinates A leaves tr(W_R S W_R^T), S the Schur complement of H_AA.
    Adding coordinate i reduces this by ||W_R S[:,i]||² / S[i,i].
    The scores are marginal and cannot be added for a joint selection.
    """
    import torch

    if not (0 < damping and math.isfinite(damping)):
        raise ValueError("Invalid regularization")
    if gram.ndim != 2 or gram.shape != (down.shape[1], down.shape[1]):
        raise ValueError("Mismatched feature space")
    indices = torch.cat([anchors, others])
    if (
        len(anchors) == 0
        or len(others) == 0
        or not torch.equal(
            indices.sort().values, torch.arange(len(gram), device=gram.device)
        )
    ):
        raise ValueError("Channel sets must partition the input")
    scale = gram.diagonal()
    ridge = scale.clamp_min(0.01 * scale.mean()) * damping + 1e-10
    columns = gram.index_select(1, anchors)
    normal = columns.index_select(0, anchors)
    normal.diagonal().add_(ridge[anchors])
    cross = columns.index_select(0, others)
    remaining = gram.index_select(0, others).index_select(1, others)
    remaining.diagonal().add_(ridge[others])
    beta = torch.cholesky_solve(cross.T, torch.linalg.cholesky(normal))
    remaining.addmm_(cross, beta, alpha=-1)
    if not (remaining.diagonal() > 0).all():
        raise RuntimeError("Degenerate conditional variance")
    output = down.index_select(1, others).to(gram.dtype) @ remaining
    scores = output.square().sum(0) / remaining.diagonal()
    if not torch.isfinite(scores).all():
        raise RuntimeError("Nonfinite conditional score")
    return scores


def choose(down, gram, width, damping, arm, seed):
    import torch

    if not 2 <= width < len(gram) or arm not in ARMS:
        raise ValueError("Unknown selection or width")
    energy = down.to(gram.dtype).square().sum(0) * gram.diagonal()
    order = torch.argsort(energy, descending=True, stable=True)
    count = width * 3 // 4
    anchors, others = order[:count], order[count:]
    scores = gains(down, gram, anchors, others, damping)
    if arm == "permuted":
        idx = torch.randperm(len(scores), generator=torch.Generator().manual_seed(seed))
        scores = scores[idx.to(scores.device)]
    selected = others[scores.topk(width - count).indices]
    return torch.cat([anchors, selected]).sort().values


def models(seed):
    from width_study import label

    return [label(seed, SIZE, method) for method in (*ARMS, "energy")]


def jobs(seed):
    from campaign import Work, exports
    from skills_probe import LAB
    from subtraction import ROOT

    for method, model in zip((*ARMS, "energy"), models(seed), strict=True):
        if method != "energy":
            yield next(exports(seed, SIZE, method))
        yield Work(
            "conditional-check-" + model,
            ROOT / model / "complete.json",
            ("./torch-run", "subtraction_eval.py", model),
            (LAB / model / "width.json",),
        )
