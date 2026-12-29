"""Fit opposite rank-one gate updates on verified teacher decision positions."""

import math
import shutil

import gate_trial as catalog
import rule_compose as mix
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

b = mix.b
ROOT = mix.ROOT / "gate"
DONE = ROOT / "fit.json"
CACHE = ROOT / "opening.npz"
METHODS = {"quiet": 1, "louder": -1}
PANELS = (
    "Training tools",
    "Training logic",
    "Other protected",
    "Catalog A",
    "Catalog B",
    "Fifth",
)


def job():
    import rule_compose_trial as trial
    from campaign import Work

    return Work(
        "rule-tool-gate",
        DONE,
        ("./torch-run", "rule_tool_gate.py"),
        (
            mix.DONE,
            trial.marker(mix.BOTH, "logic"),
            *(trial.marker(k, "tools") for k in trial.mute.FIELDS),
        ),
    )


def path(k):
    if k not in METHODS:
        raise ValueError("Unknown tool gate")
    return ROOT / (k + ".gguf")


def catalogs():
    import card_order_fit as cards

    training = {q["name"] for q, *_ in cards.lessons()}
    used = set(training)
    if len(training) != 12:
        raise ValueError("Missing training records")
    source = read(catalog.h.x.h.SNAPSHOT)
    result = {}
    for key, bench, n in zip(
        PANELS[3:5], (catalog.t.task, catalog), (96, 144), strict=True
    ):
        cases = bench.panel()
        ids = {q["name"] for q in cases}
        prompts = [bench.render(q, [], source) for q in cases]
        if len(ids) != 12 or ids & used or len(set(prompts)) != n or len(cases) != n:
            raise ValueError("Catalog overlap")
        used.update(ids)
        result[key] = prompts
    return result


def config():
    combined = mix.checked()
    doc = read(b.DONE)
    return {
        "version": 1,
        "parent": combined["sha256"],
        "rows": doc["data"]["rows"],
        "fit": doc["digest"],
        "ridge": b.a.RIDGE,
        "calibration": b.t.TOKENS,
        "check": digest(catalogs()),
        "controls": METHODS,
        "bytes": doc["config"]["bytes"],
        "parameters": doc["config"]["parameters"],
        "quantizer": checksum(b.t.b.f.o.LIB),
    }


def solve(tool, protected, gate):
    import torch

    w = b.a.direction(gate)
    if (
        tool.ndim != 2
        or protected.ndim != 2
        or not len(tool)
        or not len(protected)
        or tool.size(1) != len(w)
        or protected.size(1) != len(w)
    ):
        raise ValueError("Wrong feature width")
    x = torch.cat([tool, protected]).double()
    target = x.new_zeros(len(x))
    target[: len(tool)] = -(tool.double() @ w)
    gram = x @ x.T
    ridge = b.a.RIDGE * gram.diagonal().mean()
    if not torch.isfinite(gram).all() or not ridge > 0:
        raise ValueError("Invalid tool subspace")
    gram.diagonal().add_(ridge)
    delta = x.T @ torch.linalg.solve(gram, target)
    if not torch.isfinite(delta).all() or not delta.norm() > 0:
        raise ValueError("Invalid direction")
    copies = delta.expand(12, -1)
    return torch.cat([copies, -copies])


def export(gg, source, cfg, k, gate, delta):
    import numpy as np

    import bit_tensors
    from ffn_residual import pack

    ids = cfg["rows"]
    b.p.spans(ids[0] // 256, ids, b.WIDTH)
    layer = b.p.values(source)[0]
    stride = 3072 // 256 * 144
    weights = (gate.double() + METHODS[k] * delta).float().contiguous()
    data = pack(weights.cpu().numpy(), kind=12)
    if data.shape != (24, stride) or layer.data.nbytes != b.WIDTH * stride:
        raise ValueError("Incorrect gate layout")
    dst = path(k)
    tmp = dst.with_suffix(".partial")
    shutil.copyfile(mix.OUTPUT, tmp)
    with tmp.open("r+b") as fp:
        for idx, row in zip(ids, data, strict=True):
            fp.seek(layer.data_offset + idx * stride)
            if fp.write(row.tobytes()) != stride:
                raise ValueError("Incomplete export")
    saved = gg.GGUFReader(str(tmp))
    b.m.edit.inv.verify_bytes(source.data, saved.data, layer.data_offset, stride, ids)
    updated = b.p.values(saved)[0]
    if (
        updated.data_offset != layer.data_offset
        or not np.array_equal(updated.data.reshape(b.WIDTH, stride)[ids], data)
        or tmp.stat().st_size != cfg["bytes"]
        or sum(int(v.n_elements) for v in saved.tensors) != cfg["parameters"]
    ):
        raise ValueError("Unexpected deployment")
    sha = checksum(tmp)
    if dst.exists() and checksum(dst) != sha:
        raise ValueError("Existing candidate differs")
    tmp.replace(dst)
    return sha, bit_tensors.decode(updated, "cuda")[ids].float()


def read_prompts(tok, body, items):
    import torch

    seqs = b.m.r.live.pr.tokenize(tok, items)["direct"]
    if len(seqs) != len(items):
        raise ValueError("Incomplete tool prompts")
    features, products, residuals = [], [], []

    def observe(module, args):
        residuals.append(args[0][pos].float())

    for i in range(0, len(seqs), 12):
        block = seqs[i : i + 12]
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(p, device="cuda") for p in block],
            batch_first=True,
            padding_value=tok.pad_token_id,
        )
        pos = (
            torch.arange(len(ids), device=ids.device),
            ids.new_tensor([len(p) - 1 for p in block]),
        )
        handle = body.norm.register_forward_pre_hook(observe)
        try:
            x, y = b.capture(body, (ids, pos))
        finally:
            handle.remove()
        features.append(x)
        products.append(y)
    if len(features) != len(residuals):
        raise ValueError("Missing final normalization")
    return tuple(torch.cat(rows) for rows in (features, products, residuals))


def measurements(x, old, new):
    y = x.double()
    before = y @ b.a.direction(old)
    after = y @ b.a.direction(new)
    return [float(v.square().mean().sqrt()) for v in (after, after - before)]


def experiment(engine, body, gg, cfg):
    import numpy as np
    import torch

    source = b.load(gg, mix.OUTPUT, body)
    # Only this final normalization differs outside the MLPs of the parent.
    norm = body.norm.weight
    try:
        loaded = (
            torch.from_numpy(mix.e.norm_tensor(source).data.copy())
            .to(norm)
            .reshape_as(norm)
        )
        body.norm.weight = torch.nn.Parameter(loaded, requires_grad=False)
        gate = body.layers[b.p.LAYER].mlp.gate_proj.weight[cfg["rows"]].float()
        logic, _ = b.training(engine.tok, body, read(b.DONE)["config"])
        protect, _ = b.protect(engine.tok, body)
        tools = protect[-72:]
        other = protect[:-72]
        if [len(x) for x in (logic, tools, other)] != [512, 72, 144]:
            raise ValueError("Incomplete calibration")
        delta = solve(tools, torch.cat((logic, other)), gate)
        files = {}
        weights = {"combined": gate}
        for k in METHODS:
            files[k], weights[k] = export(gg, source, cfg, k, gate, delta)
            print("Verified packed gate", k, flush=True)
        checks = dict(zip(PANELS[:3], (tools, logic, other), strict=True))
        opening = []
        for label, prompts in catalogs().items():
            x, y, r = read_prompts(engine.tok, body, prompts)
            checks[label] = x
            opening.append((x, y[:, cfg["rows"]], r))
        # Keep these positions local for matched final-layer interventions.
        with CACHE.with_suffix(".partial").open("wb") as out:
            np.savez(
                out,
                **{
                    key: torch.cat(v).cpu().numpy()
                    for key, v in zip(
                        ("x", "product", "residual"),
                        zip(*opening, strict=True),
                        strict=True,
                    )
                },
            )
        CACHE.with_suffix(".partial").replace(CACHE)
        checks["Fifth"] = b.features(engine.tok, body, b.fifth)[0]
        scores = {
            label: {k: measurements(x, gate, v) for k, v in weights.items()}
            for label, x in checks.items()
        }
        return {
            "files": files,
            "norm": float(delta.norm()),
            "scores": scores,
            "openings": checksum(CACHE),
        }
    finally:
        body.norm.weight = norm


def validate(cfg, data):
    files = data["files"]
    if (
        set(files) != set(METHODS)
        or len({cfg["parent"], *files.values()}) != 3
        or set(data["scores"]) != set(PANELS)
        or not 0 < data["norm"] < math.inf
        or any(
            len(sha) != 64 or path(k).stat().st_size != cfg["bytes"]
            for k, sha in files.items()
        )
    ):
        raise ValueError("Invalid fitted gates")
    for table in data["scores"].values():
        if (
            set(table) != {"combined", *METHODS}
            or table["combined"][1] != 0
            or any(
                len(v) != 2 or not all(0 <= x < math.inf for x in v)
                for v in table.values()
            )
        ):
            raise ValueError("Bad activation measurement")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed gate suppression study")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run():
    cfg = config()
    if checksum(mix.OUTPUT) != cfg["parent"]:
        raise ValueError("Changed parent")
    ROOT.mkdir(parents=True, exist_ok=True)
    with b.g.model() as (engine, body, gg):
        data = experiment(engine, body, gg, cfg)
    if (
        checksum(mix.OUTPUT) != cfg["parent"]
        or cfg != config()
        or any(checksum(path(k)) != sha for k, sha in data["files"].items())
    ):
        raise ValueError("Changed gate study")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print(checked()["scores"])


if __name__ == "__main__":
    run()
