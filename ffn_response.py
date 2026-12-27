"""Choose per-layer channel orders by preserving a changed premise at fixed Q2 size."""

import hashlib
import math
import random
import shutil

import bit_map as m
import bit_tensors as t
import ffn_order as o
from binding_portable import checksum, recipe
from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint, host_snapshot
from inquiry import write
from route_transfer import load_checked
from skills_probe import digest
from width_study import read

MARKER = o.ROOT / "response.json"
SEED = 145325
BASE = "aligned"
CANDIDATES = (BASE, "energy", "profile", "spread", "random")
FITS = {
    "contrast": "Changed premise",
    "level": "Absolute output",
    "placebo": "Shuffled choices",
}
SPLITS = {"discovery": 36, "replication": 180}


def spec():
    outputs = {k: o.checked(k)["sha256"] for k in o.ARMS}
    if read(o.job().marker) != outputs:
        raise ValueError("Incomplete sorting run")
    return {
        "files": outputs,
        "map": digest(m.verified(read(m.MARKER))),
        "seed": SEED,
        "version": 1,
    }


def validate_errors(discovery):
    if set(discovery) != set(CANDIDATES):
        raise ValueError("Expected aligned and all regroupings")
    for layers in discovery.values():
        if len(layers) != o.N or any(
            len(pair) != 2 or any(v < 0 or not math.isfinite(v) for v in pair)
            for pair in layers
        ):
            raise ValueError("Invalid output errors")


def selection(discovery):
    validate_errors(discovery)
    choices = {
        key: [
            min(CANDIDATES, key=lambda k: discovery[k][i][column]) for i in range(o.N)
        ]
        for column, key in enumerate(("level", "contrast"))
    }
    choices["placebo"] = choices["contrast"].copy()
    random.Random(SEED).shuffle(choices["placebo"])
    return choices


def discrepancy(inputs, difference):
    """The second score removes the mean of each three-prompt family."""
    from torch.nn.functional import linear

    if inputs.ndim != 2 or inputs.shape[0] % 3:
        raise ValueError("Incomplete starting-letter triples")
    output = linear(inputs.double(), difference.double()).reshape(
        -1, 3, difference.shape[0]
    )
    shifted = output - output[:, :1]
    delta = shifted - shifted.mean(dim=1, keepdim=True)
    return [v.square().mean().item() for v in (output, delta)]


def capture(engine, batches):
    import torch

    collected = [[] for _ in range(o.N)]
    for ids, ends, _ in batches:
        handles = []

        def save(site, ids=ids, ends=ends):
            def record(module, args):
                collected[site].append(
                    args[0][torch.arange(len(ids), device=ids.device), ends].clone()
                )

            return record

        try:
            for i, layer in enumerate(layers_of(engine)):
                handles.append(layer.mlp.down_proj.register_forward_pre_hook(save(i)))
            backbone_of(engine)(input_ids=ids, use_cache=False)
        finally:
            for hook in handles:
                hook.remove()
    if any(len(v) != len(batches) for v in collected):
        raise ValueError("Incomplete layer capture")
    return [torch.cat(v) for v in collected]


def alternatives(books, native, aligned, device):
    import numpy as np
    import torch

    matrices = o.matrix()
    weights = {k: [] for k in CANDIDATES if k != BASE}
    metadata = {k: o.checked(k) for k in o.ARMS}
    for i in range(o.N):
        gate, up, down = o.names(i)
        for k, idx in o.orders(
            matrices[down], o.floats(native[down]), o.SEED + i
        ).items():
            manifest = metadata[k]["layers"][i]
            if (
                hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
                != manifest["order"]
            ):
                raise ValueError("Permutation mismatch")
            book = books[k]
            for key in (gate, up):
                if not np.array_equal(
                    book[key].data,
                    aligned[key]
                    .data.reshape(o.WIDTH, -1)[idx]
                    .reshape(book[key].data.shape),
                ):
                    raise ValueError("Unrelated row change")
            inverse = torch.as_tensor(np.argsort(idx), device=device)
            restored = t.decode(book[down], device).index_select(1, inverse)
            if k == "blocks":
                if not torch.equal(restored, t.decode(aligned[down], device)):
                    raise ValueError("Block control changed")
            else:
                weights[k].append(restored)
    return weights


def evaluate(engine, batches):
    import torch

    parts, correct = [], []
    check = hashlib.sha256()
    for ids, ends, labels in batches:
        h = backbone_of(engine)(input_ids=ids, use_cache=False).last_hidden_state
        logits = engine.model.lm_head(
            h[torch.arange(len(ids), device=ids.device), ends]
        ).float()
        check.update(logits.contiguous().cpu().numpy())
        parts.append(m.margins(logits, labels))
        correct.extend((logits.argmax(dim=1) == labels).tolist())
    result = torch.cat(parts)
    return {
        "margin": result[:, 0].mean().item(),
        "logp": result[:, 1].mean().item(),
        "right": correct,
        "digest": check.hexdigest(),
    }


def experiment(engine, original, weights):
    data = {k: list(m.batches(engine.tok, v)) for k, v in m.panels().items()}
    weights[BASE] = [layer.mlp.down_proj.weight.clone() for layer in layers_of(engine)]
    native = [original[t.native_names()[o.names(i)[2]]].to("cuda") for i in range(o.N)]
    errors = {}
    choices = None
    for split, batches in data.items():
        x = capture(engine, batches)
        errors[split] = {
            arm: [
                discrepancy(x[i], weights[arm][i].float() - native[i].float())
                for i in range(o.N)
            ]
            for arm in CANDIDATES
        }
        if split == "discovery":
            choices = selection(errors[split])
    if choices is None:
        raise ValueError("Missing discovery data")

    def score():
        return {k: evaluate(engine, v) for k, v in data.items()}

    before = score()
    prior = m.verified(read(m.MARKER))["scores"][BASE]
    for split, r in before.items():
        if [r["margin"], r["logp"], sum(r["right"])] != [
            prior[split][k] for k in ("margin", "logp", "hits")
        ]:
            raise ValueError("Baseline changed")
    measured = {BASE: before}
    for arm, orders in choices.items():
        candidate = [weights[k][i] for i, k in enumerate(orders)]
        with m.replace(engine, candidate, range(o.N)):
            intervention = score()
        with m.replace(engine, candidate, range(o.N), actual=True):
            measured[arm] = score()
        if intervention != measured[arm]:
            raise ValueError("Changed answer logits after physical edit")
        print(arm, sum(measured[arm]["replication"]["right"]), flush=True)
    if score() != before:
        raise ValueError("Rollback changed answers")
    return {"errors": errors, "choices": choices, "measured": measured}


def fmt(arm):
    if arm not in FITS:
        raise ValueError("Unknown policy")
    return "ffn-response-" + arm


def path(arm):
    return o.b.FOLDER / (fmt(arm) + ".gguf")


def config(arm, result):
    parent = read(o.export.DONE)[BASE]
    return {
        **recipe(o.b.SOURCE, fmt(arm)),
        "base": parent["sha256"],
        "bf16": parent["bf16"],
        "bytes": parent["bytes"],
        "map": digest(result["errors"]["discovery"]),
        "choices": result["choices"][arm],
    }


def build(arm, result, books):
    import numpy as np

    gguf = t.library()
    dest = path(arm)
    meta = config(arm, result)
    tmp = dest.with_suffix(".partial")
    shutil.copyfile(o.export.path(BASE), tmp)
    donors = {key: BASE for key in books[BASE]}
    with tmp.open("r+b") as f:
        for i, choice in enumerate(meta["choices"]):
            for key in o.names(i):
                donors[key] = choice
                source = books[choice][key]
                target = books[BASE][key]
                if (
                    source.data.shape != target.data.shape
                    or source.tensor_type != target.tensor_type
                ):
                    raise ValueError("Unmatched projection")
                f.seek(target.data_offset)
                if f.write(memoryview(source.data).cast("B")) != target.n_bytes:
                    raise ValueError("Short tensor write")
    loaded = o.table(gguf.GGUFReader(str(tmp)))
    if tmp.stat().st_size != meta["bytes"] or any(
        not np.array_equal(loaded[k].data, books[v][k].data) for k, v in donors.items()
    ):
        raise ValueError("Failed independent reload")
    meta["sha256"] = checksum(tmp)
    if dest.exists() and checksum(dest) != meta["sha256"]:
        raise ValueError("Conflicting output")
    tmp.replace(dest)
    write(dest.with_suffix(".json"), meta)
    return meta


def verified(record):
    if (
        record["spec"] != spec()
        or set(record["errors"]) != set(SPLITS)
        or set(record["measured"]) != {BASE, *FITS}
    ):
        raise ValueError("Incomplete comparison")
    for split, n in SPLITS.items():
        if split == "discovery":
            if selection(record["errors"][split]) != record["choices"]:
                raise ValueError("Changed choices")
        else:
            validate_errors(record["errors"][split])
        for metrics in record["measured"].values():
            r = metrics[split]
            if (
                len(r["right"]) != n
                or any(type(b) != bool for b in r["right"])
                or len(r["digest"]) != 64
                or not math.isfinite(r["margin"])
                or not math.isfinite(r["logp"])
                or r["logp"] > 0
            ):
                raise ValueError("Malformed scores")
    for arm in FITS:
        meta = record["exports"][arm]
        if (
            meta != read(path(arm).with_suffix(".json"))
            or any(meta[k] != v for k, v in config(arm, record).items())
            or len(meta["sha256"]) != 64
            or path(arm).stat().st_size != meta["bytes"]
        ):
            raise ValueError("Unverified order export")
    return record


def run():
    import torch

    meta = spec()
    gguf = t.library()
    _, data = t.books()
    books = {BASE: data[BASE]}
    for k in o.ARMS:
        if checksum(o.path(k)) != meta["files"][k]:
            raise ValueError("Input changed")
        books[k] = o.table(gguf.GGUFReader(str(o.path(k))))
    weights = alternatives(books, data["native"], books[BASE], "cuda")
    engine, fp = load_checked(o.b.SOURCE)
    params = dict(engine.model.named_parameters())
    if (
        fp != o.b.spec()["source"]
        or set(params) != set(t.native_names().values())
        or engine.model.lm_head.weight is not backbone_of(engine).embed_tokens.weight
    ):
        raise ValueError("Invalid parent")
    original = host_snapshot(engine.model)
    with torch.inference_mode():
        try:
            for key, name in t.native_names().items():
                t.verify_native(data["native"][key], original[name])
                if not key.endswith("_norm.weight"):
                    params[name].copy_(t.decode(books[BASE][key], "cuda"))
            low = fingerprint(engine.model)
            result = experiment(engine, original, weights)
            if low == fp or low != fingerprint(engine.model):
                raise ValueError("Failed aligned rollback")
        finally:
            for name, w in params.items():
                w.copy_(original[name])
        if fingerprint(engine.model) != fp:
            raise ValueError("Failed native rollback")
    exports = {k: build(k, result, books) for k in FITS}
    write(MARKER, verified({"spec": meta, **result, "exports": exports}))


def job():
    from campaign import Work

    return Work(
        "precision-response",
        MARKER,
        ("./torch-run", "ffn_response.py"),
        (o.job().marker, m.MARKER),
    )


if __name__ == "__main__":
    run()
