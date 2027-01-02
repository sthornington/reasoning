"""Measure isolated projection rounding by replaying the remaining transformer blocks."""

import math
import random
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import dense_reasoning_precision as z
import dense_reasoning_tokens as tokens
from binding_portable import checksum

SCRIPT = Path(__file__)
b, r, codec = z.b, z.r, z.codec
ROOT = r.ROOT / "matrix"
DONE = ROOT / "isolated.json"
BITS = (4, 5, 6)
PROJ = ("gate", "up", "down")
N = r.DEPTH * len(PROJ)
BATCH = 14
FAMILIES = 4
SEED = 7010254
SELF, TEACHER, SHUFFLE, FLAT = ARMS = ("self", "teacher", "shuffled", "uniform5")


@cache
def panels():
    q = b.q
    identity = {}
    for case in q.panel():
        identity[case.system, case.user] = case.pair
        if case.move:
            identity[q.follow(case)] = case.pair
    rows = tokens.examples()
    groups = tuple(
        tuple(item for item in rows if identity[item[1]] // FAMILIES == panel)
        for panel in range(2)
    )
    if (
        any(len(items) != 56 for items in groups)
        or len({k for g in groups for _, k, _ in g}) != 112
    ):
        raise ValueError("Incomplete calibration groups")
    return groups


@cache
def config():
    r.checked()
    return {
        "scripts": [
            checksum(item)
            for item in (SCRIPT, tokens.SCRIPT, z.SCRIPT, Path(codec.__file__))
        ],
        "source": r.config(),
        "samples": [b.digest(group) for group in panels()],
        "order": list(PROJ),
        "batch": BATCH,
    }


def optimum(losses, budget):
    """Minimize summed losses for fixed total coefficient bits, with stable ties."""
    states = {0: (0.0, ())}
    for row in losses:
        if len(row) != len(BITS) or not all(map(math.isfinite, row)):
            raise ValueError("Unexpected allocation costs")
        result = {}
        for used, (total, layout) in states.items():
            for bits, x in zip(BITS, row, strict=True):
                left = len(losses) - len(layout) - 1
                target = used + bits
                if not left * min(BITS) <= budget - target <= left * max(BITS):
                    continue
                item = total + x, layout + (bits,)
                if target not in result or item < result[target]:
                    result[target] = item
        states = result
    if budget not in states:
        raise ValueError("Infeasible bit budget")
    return list(states[budget][1])


def layouts(rows):
    if len(rows) != N:
        raise ValueError("Incomplete projection sweep")
    out = {FLAT: [5] * N}
    for key, index in ((SELF, 0), (TEACHER, 1)):
        out[key] = optimum([[entry[0][index] for entry in row] for row in rows], 5 * N)
    # Keep each projection type's distribution, shuffling layers only.
    rng = random.Random(SEED)
    shuffled = out[SELF].copy()
    for i in range(3):
        same = shuffled[i::3]
        rng.shuffle(same)
        shuffled[i::3] = same
    out[SHUFFLE] = shuffled
    return out


def rounded(weight, bits):
    """Use the production codebook, including the stored FP16 scales."""
    if bits not in BITS or weight.ndim != 2:
        raise ValueError("Invalid projection")
    out = weight.new_empty(weight.shape)
    top = (1 << (bits - 1)) - 1
    for w, y in zip(
        weight.detach().split(codec.CHUNK), out.split(codec.CHUNK), strict=True
    ):
        scale, codes = codec.codes(w, bits)
        y.copy_(((codes.float() - top) * scale.float()).view_as(w))
    return out


@contextmanager
def change(weight, bits):
    import torch

    saved = weight.detach().clone()
    try:
        with torch.no_grad():
            weight.copy_(rounded(saved, bits))
        yield
    finally:
        with torch.no_grad():
            weight.copy_(saved)
            if not torch.equal(saved, weight):
                raise ValueError("Projection did not return")


def capture(body, batch):
    """Cache the block inputs of the ordinary, unedited pass only."""

    ids, mask, y = batch
    prefix = []

    def save(module, args, kwargs):
        if len(args) != 1 or kwargs.get("cache") is not None or kwargs.get("use_cache"):
            raise ValueError("Mutable or unexpected block state")
        prefix.append((args[0].detach(), dict(kwargs)))

    handles = [
        layer.register_forward_pre_hook(save, with_kwargs=True) for layer in body.layers
    ]
    try:
        states = body(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state
    finally:
        for h in handles:
            h.remove()
    if len(prefix) != len(body.layers):
        raise ValueError("Incomplete block trace")
    selected = y >= 0
    return prefix, selected, y[selected], states[selected].clone()


def suffix(body, record, i):
    prefix, select, _, _ = record
    h = prefix[i][0]
    for j in range(i, len(body.layers)):
        h = body.layers[j](h, **prefix[j][1])
    return body.norm(h)[select]


def summaries(body, records, head):
    import torch

    h = torch.cat([record[3] for record in records])
    y = torch.cat([record[2] for record in records])
    return (head(h).float().log_softmax(-1), y)


def measure(body, records, reference, head, i):
    import torch

    h = torch.cat([suffix(body, record, i) for record in records])
    original, y = reference
    now = head(h).float().log_softmax(-1)
    logratio = original - now
    kl = (original.exp() * logratio).sum(1).mean()
    shift = logratio.gather(1, y[:, None]).mean()
    flips = (original.argmax(1) != now.argmax(1)).sum()
    return [float(kl), float(shift), int(flips)]


def verify_replay(body, groups, i):
    import torch

    for records in groups:
        if not all(
            torch.equal(suffix(body, record, i), record[3]) for record in records
        ):
            raise ValueError("Prefix reuse changed hidden states")


def valid(item):
    return (
        len(item) == 3
        and math.isfinite(item[0])
        and item[0] >= -1e-5
        and math.isfinite(item[1])
        and type(item[2]) is int
        and 0 <= item[2] <= 124
    )


def checked(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    if (
        set(data) != {"rows", "layouts", "combined"}
        or data["layouts"] != layouts(data["rows"])
        or set(data["combined"]) != set(ARMS)
    ):
        raise ValueError("Changed calibration")
    if any(len(row) != len(BITS) for row in data["rows"]):
        raise ValueError("Missing precision")
    for entries in [
        *data["combined"].values(),
        *(pair for row in data["rows"] for pair in row),
    ]:
        if len(entries) != 2 or not all(map(valid, entries)):
            raise ValueError("Invalid projection measurement")
    return data


def sweep(engine):
    from contextlib import ExitStack

    import torch

    cfg = config()
    model = r.network(engine)
    head = engine.model.lm_head
    groups = []
    for panel in panels():
        examples = sorted(
            (tokens.encode(engine.tok, item) for item in panel), key=lambda x: len(x[1])
        )
        records = [
            capture(
                model, tokens.batch(examples[start : start + BATCH], engine.tok, "cuda")
            )
            for start in range(0, len(examples), BATCH)
        ]
        if sum(v[2].numel() for v in records) != 124:
            raise ValueError("Unexpected training token count")
        groups.append(records)
    refs = [summaries(model, g, head) for g in groups]

    def score(start):
        return [
            measure(model, g, ref, head, start)
            for g, ref in zip(groups, refs, strict=True)
        ]

    rows = []
    for i, layer in enumerate(model.layers):
        verify_replay(model, groups, i)
        for w in codec.ordered(layer.mlp):
            row = []
            for bits in BITS:
                with change(w, bits):
                    row.append(score(i))
            rows.append(row)
        verify_replay(model, groups, i)
        print("Restored all projections", i, flush=True)
    orders = layouts(rows)
    combined = {}
    for arm in ARMS:
        with ExitStack() as stack:
            matrices = [w for layer in model.layers for w in codec.ordered(layer.mlp)]
            for w, bits in zip(matrices, orders[arm], strict=True):
                stack.enter_context(change(w, bits))
            combined[arm] = score(0)
        verify_replay(model, groups, 0)
        print("Restored complete feed-forward trial", arm, combined[arm], flush=True)
    for panel, records in zip(panels(), groups, strict=True):
        examples = sorted(
            (tokens.encode(engine.tok, item) for item in panel), key=lambda x: len(x[1])
        )
        for j, record in enumerate(records):
            ids, mask, _ = tokens.batch(
                examples[BATCH * j : BATCH * (j + 1)], engine.tok, "cuda"
            )
            actual = model(
                input_ids=ids, attention_mask=mask, use_cache=False
            ).last_hidden_state
            if not torch.equal(actual[record[1]], record[3]):
                raise ValueError("Fresh generation inputs changed on rollback")
    ROOT.mkdir(exist_ok=True, parents=True)
    b.ref.STORE.save(
        DONE, cfg, {"rows": rows, "layouts": orders, "combined": combined}, checked
    )
    return checked()


def job():
    from campaign import Work

    return Work("reasoning-matrix-drift", DONE, ("./torch-run", SCRIPT.name), (r.DONE,))


if __name__ == "__main__":
    import torch

    from route_revision import report_identifiers
    from rule_cross import signature

    with report_identifiers(), torch.no_grad():
        torch.set_num_threads(3)
        if not DONE.exists():
            if signature(b.SMALL) != b.SOURCES[b.SMALL]:
                raise ValueError("Original checkpoint changed")
            sweep(b.infer.Student(direct=True))
        checked()
