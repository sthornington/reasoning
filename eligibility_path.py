"""Locate changes to report matching along a path between equal-size networks."""

import argparse
import math
import random
from contextlib import contextmanager
from statistics import mean

from compact_map import COUNT, DEPTH, checked_map
from compact_transfer import inputs, model, verify
from core_fit import layers_of
from dispatch_probe import response
from eligibility import ROOT, SIZE, generate, protocol
from evidence_policy import ACTIONS, action_ids
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from subtraction_swap import exchange
from transfer import batch, encode
from width_study import SEEDS, read

POINTS = (0.125, 0.375, 0.625, 0.875)
ARMS = ("path", "pathweak", "pathrandom")


def prepare(tok, split, device="cuda"):
    import torch

    ids = action_ids(tok)
    data = []
    items = generate()[split]
    for start in range(0, len(items), 16):
        pairs = []
        for i, q in enumerate(items[start : start + 16]):
            x, y = encode(tok, q.training())
            if y[0] != ids[ACTIONS.index(q.gold[0])]:
                raise ValueError("Incorrect action token")
            for bit in (1, 2, 4, 8):
                if (
                    i & bit
                    and sum(a != b for a, b in zip(x, pairs[i ^ bit][0], strict=True))
                    != 1
                ):
                    raise ValueError("Expected a one-token change")
            pairs.append((x, y[:1]))
        b, (ix, pos, _) = batch(pairs, tok.pad_token_id, device)
        data.append((b, ix, pos, torch.tensor(ids, device=device)))
    return data


def margin(logits):
    import torch

    if logits.ndim != 2 or logits.shape[1] != 4:
        raise ValueError("Expected four possible actions")
    return torch.logsumexp(logits[:, :2], dim=1) - torch.logsumexp(logits[:, 2:], dim=1)


def grid(values):
    """Return [project, order, calls, applicability, ...], averaging over the winner and color."""
    import torch

    if len(values) % SIZE or not torch.isfinite(values).all():
        raise ValueError("Incomplete or non-finite project")
    x = values.reshape(-1, 2, 2, 2, 4, *values.shape[1:]).mean(3)
    return torch.stack(
        ((x[:, :, :, 1] + x[:, :, :, 2]) / 2, (x[:, :, :, 0] + x[:, :, :, 3]) / 2),
        dim=3,
    )


def measure(engine, data):
    import torch

    return grid(torch.cat([margin(response(engine, b)) for b in data])).cpu()


def replication_grid(logits):
    """Read the winner margins on the same forward pass, after location selection."""
    import torch

    matching = grid(margin(logits))
    qs = generate()["replicate"][: len(logits)]
    if len(qs) != len(logits) or ACTIONS[:2] != ("A", "B"):
        raise ValueError("Unexpected replication cases")
    preference = (logits[:, 0] - logits[:, 1]).reshape(-1, 2, 2, 8)
    cells = [matching]
    for label, sign in (("A", 1), ("B", -1)):
        selected = torch.tensor(
            [q.gold[0] == label for q in qs], device=logits.device
        ).reshape_as(preference)
        if not (selected.sum(-1) == 2).all():
            raise ValueError("Unbalanced winner labels")
        cells.append(sign * (preference * selected).sum(-1, keepdim=True) / 2)
    return torch.cat(cells, dim=-1)


def replicate(engine, data):
    import torch

    return replication_grid(torch.cat([response(engine, b) for b in data]).cpu())


@contextmanager
def blend(layers, others, sites, gates, last):
    """Use the same current state for both branches and propagate through both."""
    import torch

    handles = []

    def hook(i, donor):
        def mix(module, args, y):
            alt = donor(args[0])
            final = torch.arange(y.shape[1], device=y.device)[None, :] == last[:, None]
            weight = torch.where(final, gates[i, :, 1, None], gates[i, :, 0, None])
            return torch.lerp(y.float(), alt.float(), weight[..., None].float()).to(
                y.dtype
            )

        return mix

    try:
        for i in sites:
            handles.append(layers[i].mlp.register_forward_hook(hook(i, others[i].mlp)))
        yield
    finally:
        for h in handles:
            h.remove()


def integrated(engine, other, sites, data):
    import torch

    before, after = layers_of(engine), layers_of(other)
    parts = []
    for j, b in enumerate(data):
        slopes = []
        for t in POINTS:
            gates = torch.full(
                (DEPTH, len(b[0]), 2), t, device=b[0].device, requires_grad=True
            )
            with blend(before, after, sites, gates, b[2]):
                objective = margin(response(engine, b))
                (g,) = torch.autograd.grad(objective.sum(), gates)
            slopes.append(g.detach().transpose(0, 1).cpu())
        parts.append(torch.stack(slopes).mean(0))
        if j % 2:
            print("Path discovery", (j + 1) // 2, flush=True)
    return grid(torch.cat(parts))


def pooled(gradient):
    # Aggregate within each order and call budget before choosing a block.
    rows = []
    for i in range(DEPTH):
        values = []
        for order, calls in ((0, 0), (0, 1), (1, 0), (1, 1)):
            values.append(
                [
                    mean(
                        x[order][calls][1][i][phase] - x[order][calls][0][i][phase]
                        for x in gradient
                    )
                    for phase in (0, 1)
                ]
            )
        rows.append(values)
    return rows


def select(scores, sites):
    if (
        len(scores) != DEPTH
        or len(set(sites)) != 20
        or len(sites) != 20
        or not set(sites) <= set(range(DEPTH))
    ):
        raise ValueError("Incorrect eligible sites")
    effects = {i: [sum(v) for v in scores[i]] for i in sites}
    if any(len(x) != 4 or not all(map(math.isfinite, x)) for x in effects.values()):
        raise ValueError("Invalid effects")
    ranked = sorted(sites, key=lambda i: (-min(effects[i]), i))
    selected = ranked[:COUNT]
    weak = sorted(ranked[COUNT:], key=lambda i: (max(map(abs, effects[i])), i))[:COUNT]
    control = random.Random(708683).sample(
        sorted(set(sites) - set(selected) - set(weak)), COUNT
    )
    return dict(zip(ARMS, (selected, weak, control), strict=True))


def info(seed):
    old = checked_map(seed)
    return {
        "seed": seed,
        "compact": verify(model(seed, "joint")),
        "wide": old["meta"]["donor"],
        "original": old["arms"]["same"],
        "eligible": [i for i, w in enumerate(old["meta"]["widths"]) if w == 5120],
        "map": protocol("map"),
        "replicate": protocol("replicate"),
        "points": list(POINTS),
        "selection": "minimum of four signed matching effects",
        "replication_columns": [
            "mismatch",
            "match",
            "A over B when A wins",
            "B over A when B wins",
        ],
        "count": COUNT,
    }


def location(seed):
    return ROOT / str(seed) / "path.json"


def arms_for(meta, scores):
    arms = select(scores, meta["eligible"])
    if meta["seed"] != SEEDS[0]:
        first = checked(SEEDS[0])
        if meta["eligible"] != first["meta"]["eligible"]:
            raise ValueError("Different site budget")
        arms = {k: first["arms"][k] for k in ARMS}
    return {**arms, "initial": meta["original"], "all": meta["eligible"]}


def shape(values, dims):
    if not dims:
        return isinstance(values, (int, float)) and math.isfinite(values)
    return (
        isinstance(values, list)
        and len(values) == dims[0]
        and all(shape(v, dims[1:]) for v in values)
    )


def checked(seed):
    d = read(location(seed))
    meta = info(seed)
    if d["meta"] != meta or not shape(d["scores"], (DEPTH, 4, 2)):
        raise ValueError("Changed path inputs")
    if d["arms"] != arms_for(meta, d["scores"]) or set(d["groups"]) != set(d["arms"]):
        raise ValueError("Changed selection")
    for key in ("observed", "predicted"):
        if not shape(d[key], (12, 2, 2, 2)):
            raise ValueError("Invalid discovery endpoint")
    for panel in [
        d["before"],
        d["wide"],
        *(v[k] for v in d["groups"].values() for k in ("forward", "reverse")),
    ]:
        if not shape(panel, (24, 2, 2, 4)):
            raise ValueError("Invalid replication grid")
    return d


def replay(engine, seed, arm):
    import torch

    scan = checked(seed)
    with torch.no_grad():
        actual = replicate(engine, prepare(engine.tok, "replicate"))
    if scan["groups"][arm]["forward"] != actual.tolist():
        raise RuntimeError("Failed independent weight replay")
    print("Replicated matching scores", arm, len(actual), flush=True)


def run(seed):
    import torch

    meta = info(seed)
    left, a = load_checked(model(seed, "joint"))
    right, b = load_checked(inputs(seed, "joint")[0])
    if a != meta["compact"] or b != meta["wide"]:
        raise ValueError("Source mismatch")
    left.model.requires_grad_(False)
    right.model.requires_grad_(False)
    layers, donors = layers_of(left), layers_of(right)
    data = prepare(left.tok, "map")
    sites = meta["eligible"]
    grad = integrated(left, right, sites, data)
    scores = pooled(grad.tolist())
    arms = arms_for(meta, scores)
    print("Fixed sites", arms, flush=True)
    with torch.no_grad():
        start = measure(left, data)
        with exchange(layers, donors, sites):
            observed = measure(left, data) - start
        predicted = grad.sum((-1, -2))
        print("Endpoint MAE", float((observed - predicted).abs().mean()), flush=True)
        data = prepare(left.tok, "replicate")
        before = replicate(left, data)
        wide = replicate(right, data)
        with exchange(layers, donors, list(range(DEPTH))):
            if not torch.equal(replicate(left, data), wide):
                raise RuntimeError("Whole swap failed")
        groups = {}
        for arm, indices in arms.items():
            with exchange(layers, donors, indices):
                f = replicate(left, data)
                r = replicate(right, data)
            if not torch.equal(
                replicate(left, data[:2]), before[:1]
            ) or not torch.equal(replicate(right, data[:2]), wide[:1]):
                raise RuntimeError("Block swap rollback failed")
            groups[arm] = {"forward": f.tolist(), "reverse": r.tolist()}
            print(
                "Measured",
                arm,
                float((f - before)[..., :2].diff(dim=3).mean()),
                flush=True,
            )
        if not torch.equal(replicate(left, data), before) or not torch.equal(
            replicate(right, data), wide
        ):
            raise RuntimeError("Panel rollback failed")
    if fingerprint(left.model) != a or fingerprint(right.model) != b:
        raise RuntimeError("Permanent source change")
    write(
        location(seed),
        {
            "meta": meta,
            "arms": arms,
            "scores": scores,
            "observed": observed.tolist(),
            "predicted": predicted.tolist(),
            "before": before.tolist(),
            "wide": wide.tolist(),
            "groups": groups,
        },
    )


def job(seed):
    from campaign import Work
    from compact_map import job as old

    deps = [old(seed).marker]
    if seed != SEEDS[0]:
        deps.append(location(SEEDS[0]))
    return Work(
        f"matching-path-{seed}",
        location(seed),
        ("./torch-run", "eligibility_path.py", str(seed)),
        tuple(deps),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    run(p.parse_args().seed)
