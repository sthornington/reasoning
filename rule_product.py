"""Program a product of rule and name evidence into one existing FFN block."""

import math
from contextlib import ExitStack

import rule_fit as f
import rule_pack as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, r, t = f.s, f.r, p.t
DONE = r.ROOT / "product.json"
FILES = r.PHYSICAL
ONE, THREE, BOTH, ZERO, REPACK = FILES
GAIN = 8.0
DIAGNOSTICS = ("base", "ideal", "gate", "content", "learnt")


def config():
    from trained_order import source_snapshot

    with source_snapshot():
        base = r.cp.w.checked(r.BASE)
        plan, pairs = f.configuration("rule-selected")
    return {
        "version": 1,
        "parent": base["parent"],
        "recipient": base["sha256"],
        "parameters": base["parameters"],
        "bytes": base["bytes"],
        "rank": p.K,
        "layer": p.LAYER,
        "teacher": plan["teacher"],
        "pairs": plan["pairs"],
        "selection": plan["source"],
        "fit": r.TOKENS["train"],
        "calibration": t.TOKENS,
        "coefficient": GAIN,
        "ridge": r.cp.d.r.RIDGE,
        "quantizer": checksum(t.b.f.o.LIB),
    }, pairs


def payload(tok, qs, split):
    import torch

    book = r.cached(split, "direct")
    sequences = [book[r.live.DIRECT, q.prompt] for q in qs]
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(v, device="cuda") for v in sequences],
        batch_first=True,
        padding_value=tok.pad_token_id,
    )
    return ids, (
        torch.arange(len(qs), device="cuda"),
        ids.new_tensor([len(v) - 1 for v in sequences]),
    )


def capture(body, inputs):
    """Read only the last prompt positions at the last MLP and final normalization."""
    records = []

    def hook(layer, args):
        records.append(args[0][inputs[1]].float())

    with ExitStack() as stack:
        mlp = body.layers[p.LAYER].mlp
        for module in (mlp.gate_proj, mlp.down_proj, body.norm):
            stack.callback(module.register_forward_pre_hook(hook).remove)
        hidden = s.x.forward(body, inputs)
    if len(records) != 3 or records[1].shape != (len(hidden), p.WIDTH):
        raise ValueError("Wrong layer capture")
    return (*records, hidden)


def choose(activations, down, block=p.BLOCK, k=p.K):
    import torch

    energy = activations.float().square().mean(0) * down.float().square().sum(0)
    if (
        energy.numel() % block
        or not 0 < k < block
        or not torch.isfinite(energy).all()
        or energy.sum() <= 0
    ):
        raise ValueError("Unexpected energy")
    blocks = energy.view(-1, block)
    ids = blocks.argsort(dim=1, stable=True)[:, :k]
    costs = blocks.gather(1, ids).sum(1)
    winner = int(costs.argmin())
    return (
        winner,
        sorted((ids[winner] + winner * block).tolist()),
        float(costs[winner] / energy.sum()),
    )


def inverse(unembed, norm):
    """Minimum-norm output columns before renormalizing the residual."""
    import torch

    a = unembed.double() * norm.double()
    basis = torch.linalg.pinv(a)
    err = float((a @ basis - torch.eye(len(a), device=a.device)).abs().max())
    if not err < 1e-6:
        raise ValueError("Output directions dependent")
    return basis.float()


def targets(answers, scales, n):
    import torch

    if (
        len(answers) % 2
        or len(scales) != len(answers)
        or not len(answers)
        or (answers[::2] == answers[1::2]).any()
    ):
        raise ValueError("Wrong paired names")
    diff = torch.nn.functional.one_hot(answers, num_classes=n).float()
    signal = (diff[::2] - diff[1::2]).repeat_interleave(2, dim=0)
    conditions = torch.eye(2, device=scales.device).repeat(len(answers) // 2, 1)
    return conditions, signal * (GAIN * scales[:, None])


def product(gate, up, columns, reference):
    """Fold an exact bilinear residual into opposite SiLU channels."""
    import torch

    if (
        gate.ndim != 1
        or up.shape != (columns.size(1), len(gate))
        or columns.size(0) != len(gate)
    ):
        raise ValueError("Unexpected factor layout")
    scale = reference.float().square().mean().sqrt() / columns.square().mean().sqrt()
    if not 0 < float(scale) < math.inf:
        raise ValueError("Degenerate scale")
    signs = gate[None].expand(len(up), -1)
    return (
        torch.cat((signs, -signs)),
        (up / scale).repeat(2, 1),
        torch.cat((columns, -columns), dim=1) * scale,
    )


def rms(body, raw):
    return (raw.square().mean(-1) + body.norm.variance_epsilon).sqrt()


def train(engine, body, pairs):
    import torch

    by_id = {q.uid: q for q in r.validate_cases()["train"]}
    index = {name.casefold(): i for i, name in enumerate(r.NAMES)}
    selected = [
        (by_id[uid], index[answer.casefold()])
        for pair in pairs
        if pair[0][0].split("-")[1] == "logic"
        for uid, _, answer in pair
    ]
    if not selected or any(
        not q.uid.endswith("-" + str(i % 2)) for i, (q, _) in enumerate(selected)
    ):
        raise ValueError("No counterfactual pairs or missing target")
    qs = [q for q, _ in selected] + [q for q in by_id.values() if q.domain == "riddle"]
    n = len(selected)
    inputs = payload(engine.tok, qs, "train")
    train_x, train_a, raw, _ = capture(body, inputs)
    ids, pts = t.calibration(engine.tok, "cuda")
    pos = (torch.arange(len(ids), device=ids.device), pts[1][-len(ids) :])
    anchor_x, anchor_a, _, _ = capture(body, (ids, pos))
    if len(ids) != 136:
        raise ValueError("Wrong protected panel")
    features = torch.cat([train_x, anchor_x])
    answers = ids.new_tensor([a for _, a in selected])
    request, signal = targets(answers, rms(body, raw[:n]), len(index))
    outputs = features.new_zeros(len(features), len(index) + 2)
    outputs[:n, :2] = request
    outputs[:n, 2:] = signal
    coeff = r.cp.d.r.fit(
        features, features.new_zeros(outputs.size(1), features.size(1)), outputs
    )
    tok = engine.tok
    choices = [tok.encode(" " + v, add_special_tokens=False)[0] for v in r.NAMES]
    if len(set(choices)) != len(r.NAMES):
        raise ValueError("Ambiguous first token")
    columns = inverse(engine.model.lm_head.weight[choices], body.norm.weight)
    down = body.layers[p.LAYER].mlp.down_proj.weight
    block, active, share = choose(torch.cat([train_a, anchor_a]), down)
    return (
        coeff,
        columns,
        choices,
        {
            "block": block,
            "ids": active,
            "share": share,
            "examples": n,
            "positions": len(features),
        },
    )


def margins(engine, hidden, labels):
    z = engine.model.lm_head(hidden).float().gather(1, labels)
    return (z[:, 0] - z[:, 1]).tolist()


def controls(engine, body, coeff, columns, choices, info, split):
    """Replace the readout or the condition at one token, never during free generation."""
    import torch

    qs = [q for q in r.validate_cases()[split] if q.domain == "logic"]
    # Keep the scan's exact padded batch and select the logic positions.
    (ids, pos), full = s.payload(engine.tok, split, "cuda")
    keep = pos[0] % 8 < 4
    inputs = ids, (pos[0][keep], pos[1][keep])
    a = inputs[0].new_tensor([r.NAMES.index(q.answer) for q in qs])
    y = inputs[0].new_tensor(choices)[a]
    labels = torch.stack((y, y.view(-1, 2).flip(1).flatten()), 1)
    if not torch.equal(labels, full[keep]):
        raise ValueError("Wrong distinguishing token")
    x, activation, raw, hidden = capture(body, inputs)
    request, signal = targets(a, rms(body, raw), len(choices))
    fitted = x @ coeff.T
    actual, desired = fitted[:, 0], request[:, 0]
    effect = fitted[:, 2:]
    down = body.layers[p.LAYER].mlp.down_proj
    active = info["ids"]
    lost = activation[:, active] @ down.weight[:, active].float().T
    measurements = {"base": margins(engine, hidden, labels)}
    for mode, g, v in [
        ("ideal", desired, signal),
        ("gate", desired, effect),
        ("content", actual, signal),
        ("learnt", actual, effect),
    ]:
        delta = (g[:, None] * v) @ columns.T - lost

        def replace(module, args, out, delta=delta):
            changed = out.clone()
            changed[inputs[1]] = (out[inputs[1]].float() + delta).to(out.dtype)
            return changed

        handle = down.register_forward_hook(replace)
        try:
            measurements[mode] = margins(engine, s.x.forward(body, inputs), labels)
        finally:
            handle.remove()
    if not torch.equal(hidden, s.x.forward(body, inputs)):
        raise ValueError("Control rollback failed")
    return (
        inputs,
        labels,
        measurements,
        {
            "gate": actual.tolist(),
            "evidence": (effect * signal.sign())
            .sum(1)
            .div(2 * rms(body, raw))
            .tolist(),
        },
    )


def edits(k, original, coeff, columns, info):
    import torch

    ids = info["ids"]
    span = p.spans(info["block"], ids)
    down = original[-1][:, span].float().clone()
    if k == REPACK:
        return None, None, down
    if k == ZERO:
        return None, torch.zeros_like(original[1][ids]), down
    request = {ONE: coeff[0], THREE: coeff[1], BOTH: coeff[0] + coeff[1]}[k]
    rows, values, weights = product(request, coeff[2:], columns, original[-1][:, ids])
    down[:, [i - span.start for i in ids]] = weights
    return rows, values, down


def experiment(engine, gg, body, cfg, pairs):
    import bit_tensors

    coeff, columns, choices, info = train(engine, body, pairs)
    batches, measurements, details = {}, {}, {}
    for split in s.SPLITS:
        inputs, labels, probes, signals = controls(
            engine, body, coeff, columns, choices, info, split
        )
        batches[split] = inputs, labels
        measurements[split] = probes
        details[split] = signals
    ref = s.checked()[r.BASE]["base"]
    if measurements["replication"]["base"] != [
        v for i, v in enumerate(ref) if i % 8 < 4
    ]:
        raise ValueError("Rule margin changed")
    source = gg.GGUFReader(str(t.path(r.BASE)))
    original = t.core.remember(engine)[p.LAYER]
    layer = body.layers[p.LAYER]
    files = {}
    for k in FILES:
        weights = edits(k, original, coeff, columns, info)
        sha = p.pack(gg, source, t.path(k), info["block"], info["ids"], weights, cfg)

        def load(k=k):
            book = gg.GGUFReader(str(t.path(k)))
            return tuple(bit_tensors.decode(v, "cuda") for v in p.values(book))

        tensors = load()
        if k == ZERO and tensors[1][info["ids"]].count_nonzero():
            raise ValueError("Not silenced")
        with t.rollback(engine):
            t.core.assign(layer, tensors)
            for split, (inputs, labels) in batches.items():
                measurements[split][k] = margins(
                    engine, s.x.forward(body, inputs), labels
                )
            t.core.assign(layer, load())
            for split, (inputs, labels) in batches.items():
                if (
                    margins(engine, s.x.forward(body, inputs), labels)
                    != measurements[split][k]
                ):
                    raise ValueError("Different deployed margin")
        for split, (inputs, labels) in batches.items():
            if (
                margins(engine, s.x.forward(body, inputs), labels)
                != measurements[split]["base"]
            ):
                raise ValueError("Edit rollback failed")
        print("Reloaded", k, flush=True)
        files[k] = {"sha256": sha}
    return {
        "files": files,
        "channels": info,
        "measurements": measurements,
        "details": details,
    }


def validate(cfg, data):
    v = data["channels"]
    p.spans(v["block"], v["ids"])
    if (
        not 0 <= v["share"] < 1
        or not 0 < v["examples"] <= 80
        or v["positions"] != v["examples"] + 216
    ):
        raise ValueError("Invalid selection")
    if data["files"].keys() != FILES.keys() or len(
        {v["sha256"] for v in data["files"].values()}
    ) != len(FILES):
        raise ValueError("Wrong physical arms")
    for k, record in data["files"].items():
        if len(record["sha256"]) != 64 or t.path(k).stat().st_size != cfg["bytes"]:
            raise ValueError("Changed file")
    for split in s.SPLITS:
        rows = data["measurements"][split]
        if set(rows) != {*DIAGNOSTICS, *FILES} or set(data["details"][split]) != {
            "gate",
            "evidence",
        }:
            raise ValueError("Changed probe")
        for values in [*rows.values(), *data["details"][split].values()]:
            if len(values) != 4 * r.SIZES[split] or not all(map(math.isfinite, values)):
                raise ValueError("Invalid margin")


def verified():
    cfg, _ = config()
    doc = read(DONE)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed physical product")
    validate(cfg, doc["data"])
    return cfg, doc["data"]


def checked(k):
    cfg, data = verified()
    return {**cfg, **data["files"][k]}


def job():
    from campaign import Work

    return Work(
        "rule-product",
        DONE,
        ("./torch-run", "rule_product.py"),
        (r.marker("teacher", "train"), s.DONE),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, pairs = config()
    s.check_files(cfg)
    with (
        torch.no_grad(),
        card_focus.deployed(t.b.SOURCE) as (engine, gg),
        s.recipient(engine, gg) as body,
    ):
        data = experiment(engine, gg, body, cfg, pairs)
    s.check_files(cfg)
    if config()[0] != cfg or any(
        checksum(t.path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Files changed")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    verified()


if __name__ == "__main__":
    run()
