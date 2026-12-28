"""Distill a 14B crossed decision into the final Q3_K projection of a 2.39B file."""

import math
from contextlib import ExitStack

import capacity_codes as codes
import record_donor as d
import trained_order
from inquiry import write
from skills_probe import digest
from width_study import read

m, e, g = d.m, d.e, d.routes.g
PARENT = g.COMMON
MATCH, OFFSET, REVERSE = m.RECORD
DONE = m.ROOT / "record-transfer.json"
COUNT, CAP = 4, 4.0
SITE = m.COUNT - 1


@trained_order.source_snapshot()
def config():
    doc = d.checked()
    return {
        "version": 1,
        "donor": digest(doc),
        "source": g.checked()["files"][PARENT],
        "actions": list(d.routes.LABELS),
        "rows": m.f.HIDDEN,
        "count": COUNT,
        "site": SITE,
        "cap": CAP,
        "prompts": e.PROMPTS,
        "tokens": e.TOKENS,
    }


def targets(donor, base):
    """Use one split of paired responses. Protect all non-crossed decisions."""
    import torch

    if len(donor) != e.QUADS or len(base) != e.QUADS:
        raise ValueError("Incomplete fit panel")
    change = torch.tensor(donor).float() - torch.tensor(base)
    if not torch.isfinite(change).all():
        raise ValueError("Invalid correction")
    change = change.clamp(-CAP, CAP)
    wanted = change.new_zeros((3, e.COUNT))
    cells = wanted[:, : d.SIZE].view(3, e.QUADS, 4)
    cells[0, :, 1:3] = change[:, None]
    cells[1] = cells[0].mean()
    cells[2] = cells[0][:, [1, 0, 3, 2]]
    return dict(zip(m.RECORD, wanted, strict=True))


def unit_steps(levels, step):
    """Actual deployment deltas after rounding both endpoints to BF16."""
    import torch

    if (
        levels.ndim != 2
        or levels.shape != step.shape
        or levels.dtype != torch.int8
        or levels.min() < -4
        or levels.max() > 3
        or not torch.isfinite(step).all()
    ):
        raise ValueError("Bad code book")
    original = (levels * step).bfloat16().float()
    return torch.stack(
        [
            (((levels + move) * step).bfloat16().float() - original).masked_fill(
                (levels + move < -4) | (levels + move > 3), 0
            )
            for move in (-1, 1)
        ],
        1,
    )


def pursue(x, readout, levels, step, desired, count=COUNT):
    """Greedy coordinate descent. Each column changes the logits by an outer product."""
    import torch

    if (
        x.ndim != 2
        or readout.ndim != 2
        or desired.shape != (len(x), readout.shape[1])
        or levels.shape != (len(readout), x.shape[1])
        or not 0 < count <= x.shape[1]
    ):
        raise ValueError("Wrong solver dimensions")
    unit = unit_steps(levels, step)
    allowed = unit.ne(0)
    if not torch.all(allowed.any(1).sum(1) >= count):
        raise ValueError("Not enough mutable entries")
    rows, width = levels.shape
    columns = torch.empty((rows, count), dtype=torch.long)
    signs = torch.empty_like(columns, dtype=torch.int8)
    xnorm = x.square().sum(0)
    wnorm = readout.square().sum(1)
    residual = desired.clone()
    xt = x.T.contiguous()
    for j in range(count):
        for i in range(rows):
            proj = xt @ (residual @ readout[i])
            delta = unit[i]
            cost = delta * (delta * (xnorm * wnorm[i]) - 2 * proj)
            choice = int(cost.masked_fill_(~allowed[i], torch.inf).argmin())
            side, k = divmod(choice, width)
            columns[i, j] = k
            signs[i, j] = 2 * side - 1
            allowed[i, :, k] = False
            residual.addr_(xt[k], readout[i], alpha=-float(delta[side, k]))
    # Rebuild predicted effects independently from the final coordinates.
    moved = levels.scatter_add(1, columns, signs)
    shift = (moved * step).bfloat16().float() - (levels * step).bfloat16().float()
    predicted = x @ (shift.T @ readout)
    if not torch.all((shift != 0).sum(1) == count) or not torch.allclose(
        predicted, desired - residual, atol=8e-5, rtol=1e-4
    ):
        raise ValueError("Correction replay drift")
    return (
        columns,
        signs,
        [float(y.square().sum()) for y in (desired, desired - predicted)],
    )


def design(engine, ids, pair):
    """Freeze the measured divisor for the solver, then use the full model for scoring."""
    import torch

    body = e.t.core.backbone_of(engine)
    proj = body.layers[SITE].mlp.down_proj
    states, inputs, raw = [], [], []
    for batch in pair:

        def observe(bucket, pos):
            def save(module, args):
                bucket.append(args[0][pos].detach().float().cpu())

            return save

        with ExitStack() as scope:
            scope.enter_context(
                proj.register_forward_pre_hook(observe(inputs, batch[1]))
            )
            scope.enter_context(
                body.norm.register_forward_pre_hook(observe(raw, batch[1]))
            )
            states.append(e.x.forward(body, batch))
    tokens = [v for group in ids for v in group]
    hidden = torch.cat(states)
    residual = torch.cat(raw)
    scale = (
        residual.square().mean(1, keepdim=True) + body.norm.variance_epsilon
    ).sqrt()
    embedding = engine.model.lm_head.weight[tokens].float().cpu()
    readout = (embedding * body.norm.weight.float().cpu()).T.contiguous()
    if not torch.equal(body.norm(residual.to(hidden)), hidden):
        raise ValueError("Unreproducible normalization")
    return hidden, torch.cat(inputs) / scale, readout, embedding, tokens


def objective(values, tokens):
    import torch

    wanted = torch.zeros((len(values), len(tokens)))
    wanted[:, tokens.index(e.WEB)] = values
    return wanted


def execute(engine, gg, cfg, donor, *, extra=None):
    import torch

    import code_fit as codec

    body = e.t.core.backbone_of(engine)
    norm = body.norm.weight
    original = norm.clone()
    ids, panels = d.inputs(engine)
    extended = panels
    if extra is not None:
        extended = [
            [*pair, more]
            for pair, more in zip(panels, extra.batches(engine.tok), strict=True)
        ]
    before = d.capture(body, extended[0])
    reader = gg.GGUFReader(str(m.path(PARENT)))
    gain = torch.from_numpy(g.norm_tensor(reader).data.ravel().copy()).to(norm)
    tensor = next(v for v in reader.tensors if v.name == m.f.o.names(SITE)[2])
    if tensor.tensor_type.name != "Q3_K":
        raise ValueError("Expected packed student")
    raw = torch.from_numpy(tensor.data.reshape(cfg["rows"], -1).copy())
    levels, step = codec.unpack(raw)
    if not torch.equal(codec.repack(raw, levels), raw):
        raise ValueError("Source failed code round trip")
    files, metrics, results = {}, {}, {}
    try:
        with e.t.rollback(engine):
            e.t.core.restore(engine, m.decode(gg, PARENT))
            norm.copy_(gain)
            weight = body.layers[SITE].mlp.down_proj.weight
            if not torch.equal((levels * step).bfloat16().to(weight), weight):
                raise ValueError("Final projection mismatch")
            fit, x, w, head, tokens = design(engine, ids, extended[0])
            base = d.measure(engine, ids, fit[: e.COUNT])
            shifts = targets(donor["panels"][0]["contrast"], base["contrast"])
            goals = {k: objective(values, tokens) for k, values in shifts.items()}
            if extra is not None:
                goals = extra.objectives(
                    goals[MATCH], fit[e.COUNT :].float().cpu() @ head.T, ids
                )
            frozen = {}
            for k, y in goals.items():
                cols, signs, loss = pursue(x, w, levels, step, y)
                frozen[k] = (raw, levels, step, cols, signs)
                metrics[k] = loss
                print("Frozen", k, loss, flush=True)
            clean = [fit, d.capture(body, extended[1])]
            parent = [d.probe(engine, ids, v) for v in panels]
            results[PARENT] = parent
            with trained_order.source_snapshot():
                prior = d.routes.checked()["results"][PARENT]
            if [v["actions"] for v in parent] != prior or parent[0]["contrast"] != base[
                "contrast"
            ]:
                raise ValueError("Source actions drifted")
            for k, entry in frozen.items():
                planned = codes.proposed(entry, COUNT)[1].to(weight)
                with codes.apply(body, {SITE: planned}):
                    expected = [d.capture(body, v) for v in extended]
                codes.export(gg, reader, k, [SITE], {SITE: entry}, COUNT, source=PARENT)
                reloaded = m.decode(gg, k)
                if not torch.equal(reloaded[SITE][2], planned):
                    raise ValueError("File projection mismatch")
                with e.t.rollback(engine):
                    e.t.core.restore(engine, reloaded)
                    if any(
                        not torch.equal(a, d.capture(body, b))
                        for a, b in zip(expected, extended, strict=True)
                    ):
                        raise ValueError("Incorrect file replay")
                results[k] = [d.measure(engine, ids, v[: e.COUNT]) for v in expected]
                actual = (expected[0].float().cpu() - fit.float().cpu()) @ head.T
                metrics[k].append(float((actual - goals[k]).square().sum()))
                if any(
                    not torch.equal(a, d.capture(body, b))
                    for a, b in zip(clean, extended, strict=True)
                ):
                    raise ValueError("Edit rollback failed")
                files[k] = {**cfg["source"], "sha256": m.checksum(m.path(k))}
                print(k, metrics[k], flush=True)
    finally:
        norm.copy_(original)
    if not torch.equal(before, d.capture(body, extended[0])):
        raise ValueError("Initial file rollback failed")
    return {"files": files, "errors": metrics, "panels": results}


def validate(cfg, data, *, files_expected=m.RECORD):
    files = data["files"]
    ref = cfg["source"]
    if (
        set(files) != set(files_expected)
        or set(data["errors"]) != set(files)
        or set(data["panels"]) != {PARENT, *files}
        or len({v["sha256"] for v in [ref, *files.values()]}) != len(files) + 1
    ):
        raise ValueError("Missing or repeated transfer")
    d.validate(data["panels"][PARENT])
    for k, v in files.items():
        errs = data["errors"][k]
        if (
            v != {**ref, "sha256": v["sha256"]}
            or len(errs) != 3
            or any(not 0 <= val < math.inf for val in errs)
        ):
            raise ValueError("Bad export size or loss")
        d.validate(data["panels"][k], swaps=False)


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Transfer changed")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "record-transfer-239",
        DONE,
        ("./torch-run", "record_transfer.py"),
        (d.DONE, d.routes.DONE),
    )


def run(*, extra=None):
    import torch

    import card_focus

    torch.set_num_threads(1)
    spec = config if extra is None else extra.config
    cfg = spec()
    if m.checksum(m.path(PARENT)) != cfg["source"]["sha256"]:
        raise ValueError("Missing original file")
    with torch.no_grad(), card_focus.deployed(e.t.b.SOURCE) as (engine, gg):
        data = execute(engine, gg, cfg, d.checked(), extra=extra)
    if spec() != cfg or any(
        m.checksum(m.path(k)) != v["sha256"]
        for k, v in {PARENT: cfg["source"], **data["files"]}.items()
    ):
        raise ValueError("Changed student")
    (validate if extra is None else extra.validate)(cfg, data)
    write(
        DONE if extra is None else extra.DONE,
        {"config": cfg, "data": data, "digest": digest(data)},
    )
    (checked if extra is None else extra.checked)()


if __name__ == "__main__":
    run()
