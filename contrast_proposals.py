"""Find exchanges by the portion of the training signal specific to the evidence."""

import itertools
import math

from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read


def parents(guide):
    if not guide.endswith("-contrast"):
        return ()
    name = guide.split("-")[0]
    return (name + "-matched", name + "-pooled")


def metadata(n, guide):
    import block_trade as z

    if not parents(guide):
        return {}
    return {
        "contrast": 1,
        "prior": {k: read(z.marker(n, k))["digest"] for k in parents(guide)},
    }


def columns(logits, indices, labels):
    """Extract states by row and candidate tokens by column, in fixed order."""
    import torch

    if len(labels) != 36 or len(logits) != len(indices):
        raise ValueError("Incomplete token set")
    loc = [j for j, i in enumerate(indices) if i >= 64]
    ids = [indices[j] - 64 for j in loc]
    keys = [labels[i % 12 :: 12] for i in ids]
    if any(i >= 36 or len(set(k)) != 3 for i, k in zip(ids, keys, strict=True)):
        raise ValueError("Missing or repeated action")
    return ids, logits[loc].gather(1, torch.tensor(keys, device=logits.device))


def difference(scores, ids):
    """Matched loss minus pooled loss up to the target entropy constant."""
    import torch

    target = torch.tensor([i // 12 for i in ids], device=scores.device)
    return (scores.mean(1) - scores.gather(1, target[:, None]).squeeze(1)).sum() / 100


def derivative(engine, tasks, labels, drops):
    import torch

    import block_trade as z

    mask = z.mask_tensor(drops, "cuda", True)
    positions = []
    with torch.enable_grad(), z.apply(engine, mask):
        for inputs, loc, _ in tasks:
            if max(loc) < 64:
                continue
            ids, logits = columns(z.w.logits(engine, inputs), loc, labels)
            difference(logits, ids).backward()
            positions += ids
            del logits
    if (
        sorted(positions) != list(range(36))
        or mask.grad is None
        or not torch.isfinite(mask.grad).all()
        or not mask.grad.abs().sum()
    ):
        raise ValueError("Invalid conditional gradient")
    return mask.grad.tolist()


def legal(drops, gradient):
    """Effects of complete exchanges rather than single gate changes."""
    return [
        g[b] - g[a]
        for missing, g in zip(drops, gradient, strict=True)
        for a in range(len(g) - 1)
        if a not in missing
        for b in missing[:-1]
    ]


def geometry(drops, full, contrast):
    a, b = [legal(drops, g) for g in (full, contrast)]
    x, y = [math.sqrt(math.fsum(q * q for q in v)) for v in (a, b)]
    if not (0 < x < math.inf and 0 < y < math.inf):
        raise ValueError("Degenerate exchange gradient")
    cosine = math.fsum(p * q for p, q in zip(a, b, strict=True)) / (x * y)
    return y / x, cosine


def gap(scores):
    if len(scores) != 36 or any(
        len(v) != 3 or not all(map(math.isfinite, v)) for v in scores
    ):
        raise ValueError("Expected twelve tables of three states and actions")
    result = []
    for i in range(12):
        permutations = [
            math.fsum(scores[i + 12 * j][order[j]] for j in range(3))
            for order in itertools.permutations(range(3))
        ]
        result.append(permutations[0] - max(permutations[1:]))
    return result


def evaluate(engine, tasks, labels, saved):
    """Rerun the stored independent check before recording assignment margins."""
    import block_trade as z

    if z.actions.evaluate(engine, tasks, labels) != saved:
        raise ValueError("Different full-vocabulary check")
    result = [None] * 36
    for inputs, loc, _ in tasks:
        if max(loc) < 64:
            continue
        ids, logits = columns(z.w.logits(engine, inputs), loc, labels)
        for i, values in zip(ids, logits.tolist(), strict=True):
            if result[i] is not None:
                raise ValueError("Repeated tool position")
            result[i] = values
    if None in result:
        raise ValueError("Missing tool position")
    gap(result)
    return result


def prior_scores(n, guide, engine, gg, tasks, labels):
    import block_trade as z

    saved = {}
    for source in parents(guide):
        k = z.keys(n, source)[0]
        item = z.checked(k)
        if checksum(z.t.path(k)) != item["sha256"]:
            raise ValueError("Changed comparison weights")
        with z.w.decoded(engine, gg, z.t.path(k), item["drop"], True):
            saved[k] = evaluate(engine, tasks, labels, item["openings"])
    return saved


def verify(n, guide, data):
    import block_trade as z

    if not parents(guide):
        return
    prior = {z.keys(n, k)[0] for k in parents(guide)}
    scores = data["assignments"]
    if set(scores) != set(data["results"]) | prior:
        raise ValueError("Missing assignment control")
    for rows in scores.values():
        gap(rows)
    for source in parents(guide):
        k = z.keys(n, source)[0]
        z.checked(k)
    base = data["results"][z.w.pg.base(n)]["drop"]
    selected = data["history"][0][0]["moves"]
    gradients = data["initial"]
    for gradient in gradients:
        if len(gradient) != z.b.f.N or any(
            len(v) != z.b.COUNT or not all(map(math.isfinite, v)) for v in gradient
        ):
            raise ValueError("Unverified gate derivative")
    geometry(base, *gradients)
    if z.propose(base, gradients[1], 0) != selected:
        raise ValueError("Contrast moves disagree with stored contrast gradient")
    repeat(n, guide, base, gradients[0])


def repeat(n, guide, base, gradient):
    import block_trade as z

    matched = read(z.marker(n, parents(guide)[0]))["data"]["history"][0][0]["moves"]
    repeated = z.propose(base, gradient, 0)
    return compare_runs(matched, repeated, gradient)


def compare_runs(original, repeated, gradient):
    if not original or len(original) != len(repeated):
        raise ValueError("Missing proposals")
    errors = [
        abs(value - (gradient[i][b] - gradient[i][a])) for value, i, a, b in original
    ]
    if not all(map(math.isfinite, errors)):
        raise ValueError("Undefined replay")
    matches = sum(a[1:] == b[1:] for a, b in zip(original, repeated, strict=True))
    return matches, max(errors)


def report():
    import block_trade as z
    import trade_overlap as overlap

    angles = []
    scores = []
    for n, title in z.t.WIDTHS.items():
        observed = {}
        for guide in z.actions.GUIDES:
            if not parents(guide) or not z.marker(n, guide).exists():
                continue
            doc = read(z.marker(n, guide))
            entries = z.verify(n, guide, doc, z.config(n, guide))
            data = doc["data"]
            base = z.w.pg.base(n)
            before = entries[base]["drop"]
            typical, specific = data["initial"]
            observed[guide] = digest(specific)
            norm, cos = geometry(before, typical, specific)
            same, err = repeat(n, guide, before, typical)
            offers = overlap.proposals(
                z.propose(before, typical, 0), z.propose(before, specific, 0), n
            )
            angles.append(
                row(
                    title,
                    guide.split("-")[0],
                    len(legal(before, typical)),
                    f"{norm:.4f}",
                    f"{cos:+.4f}",
                    offers[0],
                    offers[3],
                    same,
                    f"{err:.3g}",
                )
            )
            for k in [
                base,
                *(z.keys(n, p)[0] for p in parents(guide)),
                *z.keys(n, guide),
            ]:
                results = entries[k] if k in entries else z.checked(k)
                margins = gap(data["assignments"][k])
                cost, *counts = z.actions.summary(results["openings"])
                scores.append(
                    row(
                        guide.split("-")[0],
                        z.t.FILES[k],
                        f"{z.average(margins):+.3f}",
                        sum(v > 0 for v in margins),
                        sum(v == 0 for v in margins),
                        f"{cost:.4f}",
                        counts[-1],
                    )
                )
        if len(observed) == 2:
            equal = "Yes" if len(set(observed.values())) == 1 else "No"
            angles.append(row(title, "Same tool derivative", equal, *["–"] * 6))
    if not angles:
        return []
    return [
        "### Which exchanges respond to a change of evidence?",
        "",
        "The [contrast experiment](ACTIVATIONS.md#which-exchanges-respond-to-a-change-of-evidence) proposes physical swaps by subtracting the contribution of the pooled targets from the matched targets. The full matched loss still decides which proposals survive. We compare gradients on all eligible within-layer exchanges at the starting cut. Ratio divides the length of the contrast vector by the length of the full gradient. Shared layers and identical swaps refer to the first eight nominations. Repeated counts full-loss proposals at identical ranks across the original and repeated computation. Max difference compares the predicted change on each of the original eight moves across runs. The contrast run must reproduce its own recorded proposals exactly.",
        "",
        "| Cut | Reasoning teacher | Exchanges | Ratio | Cosine | Shared layers | Identical swaps | Repeated /8 | Max difference |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *angles,
        "",
        "Each check question supplies three action options and three evidence states. The gap is the summed logit of the correct assignment minus the best of five incorrect assignments. An action bias shared across all states cancels. Wins require a positive gap. Action cost uses the whole vocabulary. Greedy requires all three opening tokens to be correct without any cue that each action occurs once. All rows use the same twelve questions.",
        "",
        "| Reasoning teacher | File | Mean gap | Wins | Ties | Action cost | Greedy |",
        "|---|---|---:|---:|---:|---:|---:|",
        *scores,
        "",
    ]
