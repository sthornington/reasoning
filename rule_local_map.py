"""Intervene on the missing MLP response with the reduced model's own input."""

from contextlib import ExitStack
from statistics import mean

import rule_budget_files as files
import rule_keep_turns as turns

b, q, narrow = files.b, files.q, files.narrow
c = turns.c
BATCH = 12
STAGES = ("selection", "check")
WIDTHS = (15, 24)
LEVELS = (16, 40, 64)
RIDGE = 0.05


def inputs(tok):
    """Use one phrasing per topic and direction. Keep whole database keys separate."""
    groups = turns.material()
    train, check = turns.encode(tok, groups)
    if {g[0]["gold"] for g in groups[0]} & {g[0]["gold"] for g in groups[1]}:
        raise ValueError("Repeated database key")
    original = files.aligned(b.inputs(tok))
    products = b.choice.encode(tok)
    panels = {}
    seen = set()
    for stage, data, stride in zip(STAGES, (train, check), (2, 4), strict=True):
        size = len(turns.KINDS)
        tools = [data[i : i + size] for i in range(0, len(data), size * stride)]
        if len(tools) != 12 or any(
            [y[0] for k, p, y in g[:4]] != [c.FACT, c.WEB] * 2 for g in tools
        ):
            raise ValueError("Unmatched action displays")
        answers = {
            k: [(p, y) for g in tools for name, p, y in g if name == k]
            for k in turns.KINDS
        }
        answers["product"] = products[stage]["product"]
        answers.update({k: original[stage][k] for k in b.SKILLS[2:]})
        for rows in answers.values():
            for p, y in rows:
                if tuple(p) in seen or len(p) < 8 or len(y) < 2 or y[-1] != 2:
                    raise ValueError("Repeated or incomplete response")
                seen.add(tuple(p))
        panels[stage] = answers
    return panels


def openings(panel):
    return [
        (p, y[:1])
        for rows in zip(*(panel[k] for k in turns.KINDS[:4]), strict=True)
        for p, y in rows
    ]


def points(rows):
    """Two context positions and up to four positions predicting the response."""
    return [
        (i, col)
        for i, (p, y) in enumerate(rows)
        for col in [
            len(p) // 3,
            2 * len(p) // 3,
            *[
                len(p) - 1 + j
                for j in sorted({round(k * (len(y) - 1) / 3) for k in range(4)})
            ],
        ]
    ]


def site_groups(widths):
    groups = [
        [i for i, w in enumerate(widths) if w == size * files.cut.BLOCK]
        for size in WIDTHS
    ]
    if (
        len(widths) != 26
        or list(map(len, groups)) != [8, 10]
        or widths.count(files.cut.BLOCK * 33) != 8
    ):
        raise ValueError("Unexpected deployment widths")
    return groups


def allocate(groups, score, mode):
    """Compare complementary allocations within each width, including adapter cost."""
    result = {}
    for group in groups:
        if len(group) % 2 or not group:
            raise ValueError("Unbalanced widths")
        ranked = sorted(group, key=lambda i: (-score[i], i))
        for j, i in enumerate(ranked):
            result[i] = LEVELS[1 + mode * (1 if j < len(group) // 2 else -1)]
    return result


def contrast(rows):
    # FACT minus WEB is signed by which tool should be first.
    return [
        ((x[0] - y[0]) - (x[1] - y[1])) / 2
        for x, y in zip(rows[::2], rows[1::2], strict=True)
    ]


def ranking(groups, survey):
    return {i: mean(contrast(survey[str(i)])) for group in groups for i in group}


def collect(engine, ids, ix, wide, original, sites, trace=False):
    """Measure the full and retained MLP outputs on exactly the same incoming state."""
    import torch.nn.functional as F

    import projection_exchange as replay

    pending, parts = {}, {}

    def incoming(i):
        def hook(module, args):
            pending[i] = args[0][ix]

        return hook

    def outgoing(i):
        def hook(module, args, out):
            x = pending.pop(i)
            if i in original:
                y = q.full_output(x, wide[i], original[i])
            else:
                gate, up, down = wide[i]
                y = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
            parts[i] = args[0][ix].float(), y.float() - out[ix].float()

        return hook

    body = q.core.backbone_of(engine)
    with ExitStack() as stack:
        for i in sites:
            mlp = q.core.layers_of(engine)[i].mlp
            stack.enter_context(mlp.register_forward_pre_hook(incoming(i)))
            stack.enter_context(mlp.down_proj.register_forward_hook(outgoing(i)))
        if trace:
            state, h = replay.trace(body, (ids, ix))
        else:
            body(input_ids=ids, use_cache=False)
            state = h = None
    if pending or set(parts) != set(sites):
        raise ValueError("Missing layer")
    return parts, state, h


def survey(engine, panel, wide, original, sites):
    import torch

    import projection_exchange as replay

    body = q.core.backbone_of(engine)
    vocab = engine.model.lm_head.weight[[c.FACT, c.WEB]]

    def margin(h):
        z = torch.nn.functional.linear(h, vocab).float()
        return z[:, 0] - z[:, 1]

    def patch(i, delta):
        def inject(module, args, out):
            value = out.clone()
            value[ix] = (out[ix].float() + delta).to(out)
            return value

        with body.layers[i].mlp.down_proj.register_forward_hook(inject):
            return replay.suffix(body, state, ix, i)

    tasks = openings(panel)
    rows = {str(i): [] for i in sites}
    for start in range(0, len(tasks), BATCH):
        ids, (r, p, labels) = q.pack(engine, tasks[start : start + BATCH])
        ix = (r, p)
        if labels.tolist() != [c.FACT, c.WEB] * (BATCH // 2):
            raise ValueError("Incorrect swap")
        parts, state, h = collect(engine, ids, ix, wide, original, sites, True)
        if not torch.equal(h, patch(sites[0], torch.zeros_like(parts[sites[0]][1]))):
            raise ValueError("Cached identity changed hidden state")
        base = margin(h)
        other = torch.arange(BATCH, device=ids.device) ^ 1
        for i in sites:
            delta = parts[i][1]
            values = [margin(patch(i, d)) - base for d in (delta, delta[other])]
            rows[str(i)].extend(torch.stack(values, 1).tolist())
        if not torch.equal(h, replay.forward(body, (ids, ix))):
            raise ValueError("Failed activation rollback")
        print("Checked both directions", start + BATCH, flush=True)
    return rows


def solve(x, delta, ranks, ridge=RIDGE):
    """Nested reduced-rank fits of the missing response, each row weighted by 1/||x||²."""
    import torch

    if (
        x.ndim != 2
        or delta.ndim != 2
        or len(x) != len(delta)
        or not ranks
        or not 1 <= min(ranks) <= max(ranks) <= min(*x.shape, delta.shape[1])
        or ridge <= 0
    ):
        raise ValueError("Invalid design")
    norm = x.float().norm(dim=1, keepdim=True)
    if not torch.all(norm > 0):
        raise ValueError("Missing features")
    z = x.float() / norm
    y = delta.float() / norm
    gram = z @ z.T
    # Whiten the output in sample space for the augmented ridge design.
    eig, u = torch.linalg.eigh(gram)
    eig = eig.clamp_min(0)
    target = u.T @ y
    factor = (eig / (eig + ridge)).sqrt()[:, None] * target
    _, v = torch.linalg.eigh(factor @ factor.T)
    basis = torch.linalg.qr(factor.T @ v[:, -max(ranks) :].flip(1), mode="reduced").Q
    a = (u @ ((target @ basis) / (eig + ridge)[:, None])).T @ z
    if not (torch.isfinite(a).all() and torch.isfinite(basis).all()):
        raise ValueError("Nonfinite factors")
    return {
        k: (a[:k].contiguous().half(), (basis[:, :k] * 0.5).contiguous().half())
        for k in ranks
    }


def fit(engine, panel, wide, original, sites):
    import torch

    samples = {i: [] for i in sites}
    items = sorted(
        (v for rows in panel.values() for v in rows),
        key=lambda r: len(r[0]) + len(r[1]),
    )
    for start in range(0, len(items), BATCH):
        rows = items[start : start + BATCH]
        ids, _ = q.pack(engine, rows)
        ix = tuple(torch.tensor(points(rows), device=ids.device).T)
        parts, _, _ = collect(engine, ids, ix, wide, original, sites)
        for i in sites:
            samples[i].append(parts[i])
    solutions = {}
    for i in sites:
        x, y = (torch.cat(rows) for rows in zip(*samples.pop(i), strict=True))
        if len(x) != 1278:
            raise ValueError("Unmatched fit positions")
        old = 4 if i in original else 0
        solutions[i] = solve(x, y, [r - old for r in LEVELS])
        print("Fitted missing response", i, len(x), flush=True)
    return solutions


def adapters(base, solutions, ranks):
    """One global GGUF alpha of eight, including any unchanged rank-four layers."""
    stored = {}
    for i in sorted(set(base) | set(solutions)):
        if i not in solutions:
            stored[i] = base[i]
            continue
        r = ranks[i]
        pair = solutions[i][r - (4 if i in base else 0)]
        if i in base:
            pair = narrow.combine(base[i], pair)
        a, w = pair
        if len(a) != r or w.shape[1] != r:
            raise ValueError("Unmatched rank")
        stored[i] = (a, w * (r / 4))
    return list(stored), list(stored.values())


def effective(weights):
    return [(a, w * (4 / len(a))) for a, w in weights]
