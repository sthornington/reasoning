"""Choose packed channel groups using the actual trajectory after earlier cuts."""

from contextlib import nullcontext

import rule_width_mix as mix

b, q, m, h = mix.b, mix.q, mix.m, mix.h
TASKS = {"product": 16, "tools": 24, **dict.fromkeys(b.SKILLS[2:], 4)}
MODES = ("local", "path", "paired", "rotated")
FLOOR = 1e-4


def prefixes(left, right):
    """Stop before either different token is supplied."""
    (a, y), (c, z) = left, right
    j = next((i for i, (u, v) in enumerate(zip(y, z)) if u != v), None)
    if j is None:
        raise ValueError("No decision contrast")
    return [(a + y[:j], [y[j]]), (c + z[:j], [z[j]])]


def samples(split):
    tasks = {k: split[k] if k != "tools" else m.openings(split) for k in TASKS}
    out = {}
    for key, rows in tasks.items():
        if len(rows) != 2 * TASKS[key]:
            raise ValueError("Unmatched pairs")
        out[key] = [
            item
            for a, z in zip(rows[::2], rows[1::2], strict=True)
            for item in prefixes(a, z)
        ]
    return out


def contrast(states, rotate=False):
    first, second = states[..., ::2, :], states[..., 1::2, :]
    return first - (second.roll(-1, -2) if rotate else second)


def scales(target, rotate):
    energy = target.square().sum()
    if not energy > 0:
        raise ValueError("Empty reference")
    paired = contrast(target, rotate).square().sum()
    return energy, paired.clamp_min(FLOOR * energy)


def regions():
    start = 0
    for count in TASKS.values():
        yield slice(start, start + 2 * count)
        start += 2 * count


def errors(current, target):
    """Per task relative squared error at the same question positions."""
    if current.shape != target.shape or len(target) != 2 * sum(TASKS.values()):
        raise ValueError("Incomplete states")
    import torch

    rows = []
    for s in regions():
        e = current[s] - target[s]
        energy, diff = scales(target[s], False)
        rows.append(
            torch.stack([e.square().sum() / energy, contrast(e).square().sum() / diff])
        )
    return torch.stack(rows).tolist()


def objective(pieces, uncut, target, mode):
    """For dropped set D, minimize ||sum(P[D]) - (uncut - target)||².

    Absorb the cross term into the diagonal of a binary quadratic form.
    Omit the constant offset, which is identical for every mask at this layer.
    """
    import torch

    if (
        mode not in MODES
        or uncut.shape != target.shape
        or pieces.shape[1:] != target.shape
        or len(target) != 2 * sum(TASKS.values())
    ):
        raise ValueError("Invalid selection states")
    rotate = mode == "rotated"
    full = torch.cat([pieces, (uncut - target)[None]])
    gram = 0
    for s in regions():
        energy, diff = scales(target[s], rotate)
        x = full[:, s].flatten(1)
        gram = gram + (x @ x.T) / energy
        if mode in ("paired", "rotated"):
            y = contrast(full[:, s], rotate).flatten(1)
            gram = gram + (y @ y.T) / diff
    gram = gram.double() / len(TASKS)
    form = gram[:-1, :-1].clone()
    if mode != "local":
        form.diagonal().sub_(2 * gram[:-1, -1])
    return form.cpu().numpy()


def contributions(features, layer, block):
    """One residual contribution per complete Q3_K storage group."""
    import torch

    matrices, adapter = layer
    w = matrices[2].float()
    if adapter is not None:
        a, c = adapter
        w = w + 2 * (c.float() @ a.float())
    return torch.einsum(
        "ngb,hgb->gnh",
        features.float().reshape(len(features), -1, block),
        w.reshape(len(w), -1, block),
    )


def reference(engine, split, book):
    """Save the wide trajectory only at the decision positions, plus replay arguments."""
    import torch

    inputs, contexts = [], []
    hidden = [[] for _ in range(h.DEPTH)]
    body = q.core.backbone_of(engine)
    with b.change(engine, book, [0] * h.DEPTH):
        for items in samples(split).values():
            for j in range(0, len(items), m.BATCH):
                ids, (rows, cols, _) = q.pack(engine, items[j : j + m.BATCH])
                pos = rows, cols
                cache, _ = h.trace(body, (ids, pos))
                inputs.append(cache[0][0][0])
                contexts.append((pos, [(args[1:], kw) for args, kw in cache[:-1]]))
                for i in range(h.DEPTH):
                    hidden[i].append(cache[i + 1][0][0][pos].float())
                del cache
    return inputs, contexts, [torch.cat(z) for z in hidden]


def step(layer, depth, states, contexts, observe=False):
    """Use the actual causal masks and rotary positions of each original batch."""
    import torch

    recorded, outputs, hidden = [], [], []

    def watch(module, args):
        recorded.append(args[0][pos])

    handle = (
        layer.mlp.down_proj.register_forward_pre_hook(watch)
        if observe
        else nullcontext()
    )
    with handle:
        for x, (pos, params) in zip(states, contexts, strict=True):
            args, kw = params[depth]
            y = layer(x, *args, **kw)
            outputs.append(y)
            hidden.append(y[pos].float())
    return outputs, torch.cat(hidden), torch.cat(recorded) if observe else None


def check_replay(engine, book, ref):
    """Reject any changed state before interpreting a replay intervention."""
    import torch

    states, contexts, targets = ref
    with b.change(engine, book, [0] * h.DEPTH):
        for i, layer in enumerate(q.core.layers_of(engine)):
            states, observed, _ = step(layer, i, states, contexts)
            if not torch.equal(observed, targets[i]):
                raise ValueError("Replay changed the wider model")


def run_path(engine, book, ref, cuts, original, mode=None, chosen=None):
    """Learn one mask at a time, or replay a frozen list on other inputs."""
    layers = q.core.layers_of(engine)
    states, contexts, targets = ref
    if (mode is None) == (chosen is None):
        raise ValueError("Select or test, never both")
    plan, records = [], {}
    layout = [0] * h.DEPTH

    def execute(choice, states, i, n):
        drops = layout.copy()
        drops[i] = n
        with b.change(
            engine, [{n: choice} if j == i else v for j, v in enumerate(book)], drops
        ):
            return step(layers[i], i, states, contexts)

    for i, n in enumerate(cuts):
        if n:
            if mode is not None:
                with b.change(engine, book, layout):
                    _, uncut, features = step(layers[i], i, states, contexts, True)
                pieces = contributions(features, book[i][0], b.cut.BLOCK)
                form = objective(pieces, uncut, targets[i], mode)
                mask = b.cut.choose(form, n)
            else:
                mask = chosen[i]
            if mask != original[i]:
                _, prior, _ = execute(book[i][n], states, i, n)
            else:
                prior = None
            changed = b.slice_layer(*book[i][0], mask, b.cut.BLOCK)
            states, actual, _ = execute(changed, states, i, n)
            records[str(i)] = [
                errors(actual if prior is None else prior, targets[i]),
                errors(actual, targets[i]),
            ]
        else:
            mask = []
            with b.change(engine, book, layout):
                states, actual, _ = step(layers[i], i, states, contexts)
        plan.append(mask)
    return plan, {"cuts": records, "final": errors(actual, targets[-1])}


def final_states(engine, split):
    import torch

    body = q.core.backbone_of(engine)
    values = []
    for items in samples(split).values():
        for j in range(0, len(items), m.BATCH):
            ids, (rows, cols, _) = q.pack(engine, items[j : j + m.BATCH])
            pos = rows, cols
            cache, _ = h.trace(body, (ids, pos))
            values.append(cache[-1][0][0][pos].float())
            del cache
    return torch.cat(values)


def paired(rows):
    """Require both continuations of the same contrast, including later calls."""
    paths = mix.group(rows)

    def flags(values):
        return [v[1] for v in values]

    def both(a, b):
        return [x and y for x, y in zip(a, b, strict=True)]

    hits = {
        "product": flags(paths["Products"]),
        "tools": both(flags(paths["Card"]), flags(paths["Web"]))
        + both(flags(paths["Other"]), flags(paths["Mismatch"])),
    }
    for k in b.SKILLS[2:]:
        items = flags(paths[k])
        hits[k] = both(items[::2], items[1::2])
    if {k: len(v) for k, v in hits.items()} != TASKS:
        raise ValueError("Incomplete decision pairs")
    return {(k, i) for k, v in hits.items() for i, ok in enumerate(v) if ok}
