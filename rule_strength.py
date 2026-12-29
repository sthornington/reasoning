"""Separate four-way clue errors inside a signed MLP path from competing logits."""

import math
import shutil

import rule_confirm as confirm
import rule_signed as edit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, p, s, r = edit.t, edit.p, edit.s, edit.r
BASE = edit.MINUS
DOUBLE, HALF = "track-24-cluedouble", "track-24-cluehalf"
FACTORS = {DOUBLE: 2.0, HALF: 0.5}
PANELS = {**edit.swaps.PANELS, "Confirmation": confirm}
DONE = r.ROOT / "strength.json"
N = 96


def job():
    from campaign import Work

    return Work(
        "rule-strength",
        DONE,
        ("./torch-run", "rule_strength.py"),
        (edit.DONE, confirm.INPUTS),
    )


def config():
    cfg, data = edit.verified()
    info = read(edit.g.DONE)["data"]["channels"]
    p.spans(info["block"], info["ids"])
    if digest(info) != cfg["selection"] or set(FACTORS) != set(r.STRENGTH):
        raise ValueError("Wrong channel selection")
    return {
        **cfg,
        "strength": 1,
        "factors": FACTORS,
        "panels": {label: bench.TOKENS for label, bench in PANELS.items()},
        "signed_source": data["files"][BASE]["sha256"],
    }, info["ids"]


def scaled(buf, factor):
    """Q4_K has two half precision multipliers followed by 140 other bytes."""
    import numpy as np

    if (
        buf.dtype != np.uint8
        or buf.size % 144
        or not buf.size
        or factor not in (2.0, 0.5)
    ):
        raise ValueError("Expected complete Q4_K blocks")
    out = buf.copy().reshape(-1, 144)
    fields = out[:, :4].view("<f2")
    exact = fields.astype(np.float32) * factor
    fields[:] = exact
    if not np.isfinite(fields).all() or not np.array_equal(fields, exact):
        raise ValueError("Scale change would lose precision")
    return out.reshape(buf.shape)


def export(gg, cfg, channels, key, *, packed=None):
    import numpy as np

    path = t.path(key)
    src = t.path(BASE)
    source = gg.GGUFReader(str(src))
    up = p.values(source)[1]
    stride = t.b.f.HIDDEN // p.BLOCK * 144
    if up.data.nbytes != p.WIDTH * stride:
        raise ValueError("Unexpected up layout")
    temp = path.with_suffix(".partial")
    shutil.copyfile(src, temp)
    changed = {}
    with temp.open("r+b") as out:
        if packed is not None and (
            packed.shape != (len(channels), stride) or packed.dtype != np.uint8
        ):
            raise ValueError("Incorrect Q4_K rows")
        for j, i in enumerate(channels):
            offset = up.data_offset + i * stride
            block = (
                scaled(source.data[offset : offset + stride], FACTORS[key])
                if packed is None
                else packed[j]
            )
            changed[offset] = block
            out.seek(offset)
            out.write(block.tobytes())
    saved = gg.GGUFReader(str(temp))
    if (
        temp.stat().st_size != cfg["bytes"]
        or sum(int(v.n_elements) for v in saved.tensors) != cfg["parameters"]
        or p.values(saved)[1].data_offset != up.data_offset
    ):
        raise ValueError("Wrong export")
    edit.inv.verify_bytes(source.data, saved.data, up.data_offset, stride, channels)
    for i, block in changed.items():
        if not np.array_equal(saved.data[i : i + stride], block):
            raise ValueError("Wrong gain")
    sha = checksum(temp)
    temp.replace(path)
    return {"sha256": sha}


def identities(qs):
    result = []
    for i, q in enumerate(qs):
        names = edit.f.names.roles(q.prompt)
        first = [q.answer, qs[i ^ 1].answer]
        rest = [name for name in names if name not in first]
        if len(rest) != 2 or len(set(names)) != 4 or not q.uid.endswith(f"-{i % 2}"):
            raise ValueError("Ambiguous alternatives")
        result.append([r.NAMES.index(x) for x in first + rest])
    return result


def branch(pos, channels, gain):
    def change(layer, args, output):
        value = output.clone()
        z = value[pos]
        z[:, channels] *= gain
        value[pos] = z
        return value

    return change


def choices(engine, body, panel):
    inputs, labels = edit.swaps.payload(engine, panel)
    ids = identities(edit.swaps.cases(panel))
    tokens = [
        engine.tok.encode(" " + name, add_special_tokens=False)[0] for name in r.NAMES
    ]
    names = labels.new_tensor(tokens)[labels.new_tensor(ids)]
    if not names[:, :2].equal(labels):
        raise ValueError("Mismatched winners")
    return inputs, names


def scan(engine, body, batch, channels):
    import torch

    inputs, names = batch
    mlp = body.layers[p.LAYER].mlp
    _, act, _, before = edit.g.capture(body, inputs)
    delta = act[:, channels] @ mlp.down_proj.weight[:, channels].float().T
    basis = engine.model.lm_head.weight[names].float()
    isolated = (basis * body.norm.weight.float() * delta[:, None]).sum(-1)

    def readout(hidden):
        return engine.model.lm_head(hidden).float().gather(1, names).tolist()

    values = {BASE: readout(before), "Isolated": isolated.tolist()}
    for label, gain in {"Removed": 0.0, **FACTORS}.items():
        hook = mlp.up_proj.register_forward_hook(branch(inputs[1], channels, gain))
        try:
            values[label] = readout(s.x.forward(body, inputs))
        finally:
            hook.remove()
    if not torch.equal(before, s.x.forward(body, inputs)):
        raise ValueError("Activation rollback failed")
    return values


def experiment(engine, body, gg, cfg, channels):
    import torch

    import bit_tensors

    def load(k):
        book = gg.GGUFReader(str(t.path(k)))
        return tuple(bit_tensors.decode(v, "cuda") for v in p.values(book))

    # Commit both sets of weights before evaluating any of the new prompts.
    files = {k: export(gg, cfg, channels, k) for k in FACTORS}
    reference = load(BASE)
    batches = {k: choices(engine, body, b) for k, b in PANELS.items()}
    layer = body.layers[p.LAYER]
    initial = {k: s.x.forward(body, v[0]) for k, v in batches.items()}
    scores = {}
    for key in (BASE, *FACTORS):
        weights = load(key)
        for i in range(3):
            expected = reference[i].clone()
            if i == 1:
                expected[channels] *= FACTORS.get(key, 1.0)
            if not torch.equal(weights[i], expected):
                raise ValueError("Decoded file differs from predicted change")
        with t.rollback(engine):
            t.core.assign(layer, weights)
            for label, batch in batches.items():
                if key == BASE:
                    scores[label] = scan(engine, body, batch, channels)
                hidden = s.x.forward(body, batch[0])
                observed = engine.model.lm_head(hidden).float().gather(1, batch[1])
                if observed.tolist() != scores[label][key]:
                    raise ValueError("File disagrees with last-token intervention")
        if not all(
            torch.equal(initial[k], s.x.forward(body, v[0])) for k, v in batches.items()
        ):
            raise ValueError("Physical rollback failed")
        print("Verified four-name predictions", key, flush=True)
    return {"files": files, "scores": scores}


def validate(cfg, data):
    files = data["files"]
    if (
        set(files) != set(FACTORS)
        or len({cfg["signed_source"]} | {v["sha256"] for v in files.values()}) != 3
        or any(
            len(v["sha256"]) != 64 or t.path(k).stat().st_size != cfg["bytes"]
            for k, v in files.items()
        )
        or set(data["scores"]) != set(PANELS)
    ):
        raise ValueError("Missing distinct physical edits")
    for label, table in data["scores"].items():
        if set(table) != {BASE, *FACTORS, "Isolated", "Removed"} or any(
            len(v) != N or any(len(x) != 4 or not all(map(math.isfinite, x)) for x in v)
            for v in table.values()
        ):
            raise ValueError("Changed four-way probe")
        if label != "Confirmation":
            previous = read(edit.DONE)["data"]["files"][BASE]["swaps"][label]["Base"]
            if [x[0] - x[1] for x in table[BASE]] != previous:
                raise ValueError("Original two-name margin failed to reproduce")


def verified():
    cfg, _ = config()
    doc = read(DONE)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Unexpected strength measurement")
    validate(cfg, doc["data"])
    return cfg, doc["data"]


def checked(k):
    cfg, data = verified()
    return {**cfg, "sha256": data["files"][k]["sha256"]}


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, channels = config()

    def check():
        s.check_files(cfg)
        if checksum(t.path(BASE)) != cfg["signed_source"]:
            raise ValueError("Changed signed source")

    check()
    with (
        torch.no_grad(),
        card_focus.deployed(t.b.SOURCE) as (engine, gg),
        s.recipient(engine, gg) as body,
    ):
        data = experiment(engine, body, gg, cfg, channels)
    check()
    if config()[0] != cfg or any(
        checksum(t.path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Changed inputs or output")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    verified()


if __name__ == "__main__":
    run()
