"""Learn a low-rank prediction of the residual removed by the first physical cut."""

import math
from statistics import mean

import block_response as base
import down_lora as d
import second_width as s
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

b = base.b
SOURCE = "cut-joint"
ROOT = b.BASE / "residual"
DONE = ROOT / "learned.json"
ARMS = {"aligned": "Rank eight", "scrambled": "Output shuffle"}
POINTS, RIDGE, SEED = 8, 0.05, 261217


def path(key):
    if key not in ARMS:
        raise ValueError("Unexpected correction")
    return ROOT / (key + ".gguf")


def prompts():
    return [
        [{k: r[k] for k in ("system", "user")} for r in group]
        for group in s.calibration()
    ]


def spec():
    info = b.checked(SOURCE)
    return {
        "version": 1,
        "student": info["sha256"],
        "base": info["source"],
        "intact": info["parent"],
        "plan": info["plan"],
        "prompts": digest(prompts()),
        "points": POINTS,
        "ridge": RIDGE,
        "seed": SEED,
        "rank": d.RANK,
        "alpha": d.ALPHA,
    }


def factors(x, y, rank, ridge):
    """Reduced rank ridge in the sample basis, with a floor for inactive channels."""
    import torch

    if not 0 < rank <= min(*x.shape, *y.shape) or len(x) != len(y) or ridge <= 0:
        raise ValueError("Invalid regression")
    energy = x.square().sum(0)
    scale = energy.clamp_min(0.01 * energy.mean()).clamp_min(1e-10).rsqrt()
    z = x * scale
    lam, u = torch.linalg.eigh(z @ z.T)
    lam = lam.clamp_min(0)
    target = u.T @ y
    # Right singular vectors of the fitted response in the augmented ridge problem.
    weighted = (lam / (lam + ridge)).sqrt()[:, None] * target
    _, left = torch.linalg.eigh(weighted @ weighted.T)
    basis, _ = torch.linalg.qr(weighted.T @ left[:, -rank:], mode="reduced")
    coeff = (target @ basis) / (lam + ridge)[:, None]
    a = ((u @ coeff).T @ z) * scale
    return a, basis


def collect(engine, rows):
    import torch

    states = [[] for _ in range(b.f.N)]
    for start in range(0, len(rows), 12):
        batch = [
            s.n.transfer.encode(engine.tok, {**row, "gold": ""})[0]
            for row in rows[start : start + 12]
        ]
        if min(map(len, batch)) < POINTS:
            raise ValueError("Short prefix")
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(row, device="cuda") for row in batch],
            batch_first=True,
            padding_value=engine.tok.pad_token_id,
        )
        ends = ids.new_tensor([len(row) - 1 for row in batch])
        idx = torch.arange(len(batch), device=ids.device)[:, None]
        pos = ends[:, None] * torch.arange(POINTS, device=ids.device) // (POINTS - 1)

        def capture(i, idx=idx, pos=pos):
            def hook(module, args):
                states[i].append(args[0][idx, pos].flatten(0, 1))

            return hook

        handles = []
        try:
            for i, layer in enumerate(base.core.layers_of(engine)):
                handles.append(
                    layer.mlp.down_proj.register_forward_pre_hook(capture(i))
                )
            base.core.backbone_of(engine)(input_ids=ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
    return [torch.cat(parts) for parts in states]


def learn(engine, indices):
    import torch

    train, test = [collect(engine, group) for group in prompts()]
    edits = {k: [] for k in ARMS}
    scores = {k: [] for k in ARMS}
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    for i, ((_, _, w), ids) in enumerate(
        zip(base.core.remember(engine), indices, strict=True)
    ):
        missing = torch.ones(w.shape[1], device=w.device, dtype=torch.bool)
        missing[ids] = False
        lost = w[:, missing].float()
        x, y = [
            (z[:, ids].float(), z[:, missing].float() @ lost.T)
            for z in (train[i], test[i])
        ]
        a, v = factors(*x, d.RANK, RIDGE)
        perm = torch.randperm(len(v), device=w.device, generator=generator)
        for key, out in zip(ARMS, (v, v[perm]), strict=True):
            pair = (a.half(), (out * (d.RANK / d.ALPHA)).half())
            edits[key].append(pair)
            prediction = d.adapter(y[0], *pair)
            scores[key].append(
                float(1 - (y[1] - prediction).square().sum() / y[1].square().sum())
            )
        print("Layer", i + 1, *(round(scores[k][-1], 4) for k in ARMS), flush=True)
    return edits, scores


def analyze(engine, g, cfg):

    plan = read(b.DONE)["records"]
    ids = base.coordinates(plan, SOURCE, "cuda")
    base.parent(engine, base.decode(g, b.o.path(b.SOURCE), cfg["intact"]))
    panels = base.batches(engine.tok)
    parent = base.logits(engine, panels)
    original = base.core.remember(engine)
    cut = base.condensed(engine, base.decode(g, b.path(SOURCE), cfg["student"]), ids)
    if not base.trial(engine, panels, ids, cut)["match"]["exact"]:
        raise ValueError("Mask disagrees with physical cut")
    edits, scores = learn(engine, ids)
    base.check_equal(parent, base.logits(engine, panels))
    result = {}
    try:
        base.core.restore(engine, cut)
        before = base.logits(engine, panels)
        for key in ARMS:
            with d.install(engine, edits[key]):
                active = base.logits(engine, panels)
            base.check_equal(before, base.logits(engine, panels))
            loaded = d.export(g, path(key), edits[key])
            with d.install(engine, loaded):
                base.check_equal(active, base.logits(engine, panels))
            base.check_equal(before, base.logits(engine, panels))
            result[key] = {
                "sha256": checksum(path(key)),
                "bytes": path(key).stat().st_size,
                "reduction": scores[key],
                "guards": base.measurements(active, panels),
            }
    finally:
        base.core.restore(engine, original)
    base.check_equal(parent, base.logits(engine, panels))
    return result


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    engine, fp = base.load_checked(b.o.t.SOURCE)
    if fp != cfg["base"]:
        raise ValueError("Changed source")
    native = base.host_snapshot(engine.model)
    with torch.inference_mode():
        try:
            data = analyze(engine, base.tensors.library(), cfg)
        finally:
            for name, w in engine.model.named_parameters():
                w.copy_(native[name])
    if base.fingerprint(engine.model) != fp:
        raise ValueError("Failed rollback")
    validate(cfg, data)
    write(DONE, {"spec": cfg, "data": data, "digest": digest(data)})


def validate(cfg, data):
    if cfg != spec() or set(data) != set(ARMS):
        raise ValueError("Different residual fit")
    for key, val in data.items():
        if (
            val["sha256"] != checksum(path(key))
            or val["bytes"] != path(key).stat().st_size
            or len(val["reduction"]) != b.f.N
            or any(not math.isfinite(x) or x > 1 for x in val["reduction"])
        ):
            raise ValueError("Incorrect correction")
    if (
        len({v["bytes"] for v in data.values()}) != 1
        or len({v["sha256"] for v in data.values()}) != 2
    ):
        raise ValueError("Unmatched adapters")


def checked():
    doc = read(DONE)
    if doc["digest"] != digest(doc["data"]):
        raise ValueError("Corrupt record")
    validate(doc["spec"], doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work("residual-fit", DONE, ("./torch-run", "residual_lora.py"), (base.DONE,))


if __name__ == "__main__":
    if not DONE.exists():
        run()
    for k, rec in checked().items():
        print(k, mean(rec["reduction"]))
