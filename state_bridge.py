"""Transport a trained LoRA through a physical width change using paired activations."""

import math
from contextlib import contextmanager

import projection_fold as fold
import state_fit as s
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = s.ROOT / "narrow"
DONE = ROOT / "mapped.json"
BASE = "fold-protect"
SOURCE = "steps"
EDITS = {
    "map-pair": "1.71B, paired",
    "map-level": "1.71B, ordinary",
    "map-swap": "1.71B, reversed",
}
FILES = {BASE: "1.71B unadapted", **EDITS}
RIDGE = 0.05
WEIGHT = 2.0


def path(k):
    if k == BASE:
        return fold.path(BASE)
    if k not in EDITS:
        raise ValueError("Unknown projection")
    return ROOT / (k + ".gguf")


def config():
    cfg = fold.spec()
    return {
        "version": 1,
        "wide": s.spec(SOURCE)["model"],
        "adapter": s.checked(SOURCE)["sha256"],
        "narrow": fold.checked(BASE)["sha256"],
        "bytes": cfg["bytes"],
        "parameters": cfg["parameters"],
        "ridge": RIDGE,
        "change": WEIGHT,
        "training": s.spec(SOURCE)["content"],
    }


def arrays(record, role):
    """Restrict the second loss to within-question differences of the matched pairs."""
    pairs, other = record
    if (
        role not in EDITS
        or pairs.ndim != 2
        or len(pairs) % 2
        or pairs.shape[1] != other.shape[1]
    ):
        raise ValueError("Invalid contrasts")
    import torch

    x = torch.cat([pairs, other]).float()
    if role == "map-level":
        return x
    delta = pairs[0::2].float() - pairs[1::2].float()
    # Both matched objectives have exactly the same feature covariance.
    return torch.cat([x, WEIGHT * delta])


def solve(source, target, role):
    import torch

    x = arrays(source, role)
    y = arrays(target, role)
    if role == "map-swap":
        y[-len(target[0]) // 2 :] *= -1
    if len(x) != len(y) or len(source[0]) != len(target[0]):
        raise ValueError("Position mismatch")
    energy = x.square().sum(0)
    scale = energy.clamp_min(0.01 * energy.mean()).clamp_min(1e-8).rsqrt()
    z = x * scale
    gram = z.T @ z
    gram.diagonal().add_(RIDGE)
    a = torch.cholesky_solve(z.T @ y, torch.linalg.cholesky(gram))
    return (a.T * scale).contiguous()


def donor(g, source=SOURCE, *, device="cuda"):
    meta = s.checked(source)
    return load_adapter(g, s.path(source), meta["sha256"], s.n.b.WIDTH, device)


def load_adapter(g, file, sha, width, device="cuda", *, rank=s.d.RANK):
    import torch

    book = g.GGUFReader(str(file))
    if rank <= 0 or float(book.fields[g.Keys.Adapter.LORA_ALPHA].contents()) != (
        rank * s.d.ALPHA / s.d.RANK
    ):
        raise ValueError("Scale mismatch")
    weights = {x.name: x.data for x in book.tensors}
    pairs = [
        tuple(
            torch.from_numpy(weights[s.n.b.f.o.names(i)[2] + end].copy()).to(device)
            for end in (".lora_a", ".lora_b")
        )
        for i in range(s.n.b.f.N)
    ]
    if (
        any(
            a.shape != (rank, width) or b.shape != (s.d.HIDDEN, rank)
            for a, b in pairs
        )
        or len(weights) != 2 * s.n.b.f.N
        or checksum(file) != sha
    ):
        raise ValueError("Different donor")
    return pairs


@contextmanager
def narrow(cfg):
    """Use the exact recipient scales and tensors, with independent output checks."""
    import torch

    base = fold.base
    with fold.f.deployed() as (engine, g, panels, raw):
        src = base.decode(g, path(BASE), cfg["narrow"])
        old = base.core.remember(engine)
        blocks = [
            tuple(base.tensors.decode(src[k], "cuda") for k in s.n.b.f.o.names(i))
            for i in range(s.n.b.f.N)
        ]
        try:
            base.core.restore(engine, blocks)
            before = base.logits(engine, panels)
            if base.measurements(before, panels) != fold.checked(BASE)["encoded"]:
                raise ValueError("Wrong recipient")
            fp = base.fingerprint(engine.model)
            yield engine, g
            base.check_equal(before, base.logits(engine, panels))
            if fp != base.fingerprint(engine.model):
                raise ValueError("Changed recipient")
        finally:
            with torch.no_grad():
                base.core.restore(engine, old)
            base.check_equal(raw, base.logits(engine, panels))


def positions(items):
    # A short prefix never contains the first differing decision.
    matched, other = [], []
    for qs, teacher in items:
        for work in (True, False):
            matched.extend(x for x, _, _ in s.divergence(qs, work))
        other.extend(x for x, _ in teacher)
    return matched, other


def capture(engine, prompts, params=None):
    import torch
    import torch.nn.functional as F

    layers = s.n.base.core.layers_of(engine)
    values = [[] for _ in layers]
    hooks = []

    def grab(i):
        def hook(module, args):
            x = args[0][idx, ends]
            if params is not None:
                x = F.linear(x.float(), params[i][0].float())
            values[i].append(x)

        return hook

    try:
        for i, layer in enumerate(layers):
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(grab(i)))
        for rows in prompts:
            for start in range(0, len(rows), 16):
                batch = rows[start : start + 16]
                ids, (idx, ends, _) = s.n.transfer.batch(
                    [(q, [2]) for q in batch], engine.tok.pad_token_id, "cuda"
                )
                s.n.base.core.backbone_of(engine)(input_ids=ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return [torch.cat(v).split([len(r) for r in prompts]) for v in values]


def effects(engine, panels):
    import torch

    return torch.stack([s.predict(engine, p) for p in panels])


@contextmanager
def inject(engine, targets, params, swap):
    # Causal diagnostic only. Supply the donor correction at the tested position.
    handles = []
    cursor = [0] * len(params)

    def add(i):
        def hook(module, args, out):
            import torch
            import torch.nn.functional as F

            data = targets[i]
            lo = cursor[i]
            hi = lo + len(out)
            cursor[i] = hi
            loc = data[lo:hi]
            if swap:
                loc = loc.view(-1, 2, loc.shape[1]).flip(1).flatten(0, 1)
            delta = F.linear(loc, params[i][1].float()) * (s.d.ALPHA / s.d.RANK)
            val = out.clone()
            val[torch.arange(len(out), device=out.device), indices[lo:hi]] += delta.to(
                out
            )
            return val

        return hook

    indices = targets[-1]
    try:
        for i, layer in enumerate(s.n.base.core.layers_of(engine)):
            handles.append(layer.mlp.down_proj.register_forward_hook(add(i)))
        yield
        if any(v != len(indices) for v in cursor):
            raise ValueError("Unmatched diagnostic")
    finally:
        for h in handles:
            h.remove()


def retained(y, pred):
    def metric(a, b):
        return float(1 - (a - b).square().sum() / a.square().sum().clamp_min(1e-12))

    def diff(x):
        return x[::2] - x[1::2]

    return [metric(y, pred), metric(diff(y), diff(pred))]


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    with torch.no_grad(), s.card_focus.deployed(s.n.SOURCE) as (wide, g):
        full = donor(g)
        batches, panels = s.tokenize(wide, s.lessons.lessons())
        if digest(batches) != s.checked(SOURCE)["batches"]:
            raise ValueError("Unexpected calibration")
        inputs = positions(batches)
        probes = [x for panel in panels for group in panel for x, _, _ in group]
        with s.d.install(wide, full):
            if [s.summary(p) for p in effects(wide, panels)] != s.checked(SOURCE)[
                "active"
            ]:
                raise ValueError("Wrong donor predictions")
            targets = capture(wide, (*inputs, probes), full)
        print("Donor observations", list(map(len, inputs)), len(probes), flush=True)
    del wide
    torch.cuda.empty_cache()
    data = {"scores": {}, "edits": {}}
    with torch.no_grad(), narrow(cfg) as (engine, g):
        if s.tokenize(engine, s.lessons.lessons()) != (batches, panels):
            raise ValueError("Different tokenization")
        x = capture(engine, (*inputs, probes))
        before = effects(engine, panels)

        def record(name, val):
            data["scores"][name] = [s.summary(p) for p in val]
            print(
                name,
                [[p["both"] for p in split] for split in data["scores"][name]],
                flush=True,
            )

        record(BASE, before)
        zs = [v[-1] for v in targets] + [
            torch.tensor([len(x) - 1 for x in probes], device="cuda")
        ]
        for swap in (False, True):
            with inject(engine, zs, full, swap):
                record("exchanged" if swap else "injected", effects(engine, panels))
            if not torch.equal(before, effects(engine, panels)):
                raise ValueError("Activation rollback failed")
        for k in EDITS:
            params = []
            quality = []
            for values, teacher, (_, b) in zip(x, targets, full, strict=True):
                a = solve(values[:2], teacher[:2], k).half()
                params.append((a, b))
                truth = teacher[2] @ b.float().T
                estimate = values[2].float() @ a.float().T @ b.float().T
                quality.append(retained(truth, estimate))
            with s.d.install(engine, params):
                active = effects(engine, panels)
            loaded = s.d.export(g, path(k), params)
            with s.d.install(engine, loaded):
                if not torch.equal(active, effects(engine, panels)):
                    raise ValueError("Reload mismatch")
            if not torch.equal(before, effects(engine, panels)):
                raise ValueError("Adapter rollback failed")
            record(k, active)
            data["edits"][k] = {
                "quality": quality,
                "bytes": path(k).stat().st_size,
                "sha256": checksum(path(k)),
            }
    if cfg != config():
        raise ValueError("Changed inputs")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})


def validate(data):
    if set(data["edits"]) != set(EDITS) or set(data["scores"]) != set(FILES) | {
        "injected",
        "exchanged",
    }:
        raise ValueError("Missing treatments")
    for k, v in data["edits"].items():
        if (
            len(v["quality"]) != s.n.b.f.N
            or not all(
                len(pair) == 2 and all(map(math.isfinite, pair))
                for pair in v["quality"]
            )
            or v["bytes"] != path(k).stat().st_size
            or checksum(path(k)) != v["sha256"]
        ):
            raise ValueError("Bad projection")
    if len({v["bytes"] for v in data["edits"].values()}) != 1:
        raise ValueError("Unmatched projection sizes")
    for rec in data["scores"].values():
        if len(rec) != 2 or any(
            len(pair) != 2
            or any(
                len(x["margin"]) != 16
                or not all(map(math.isfinite, x["margin"]))
                or not 0 <= x["both"] <= 16
                for x in pair
            )
            for pair in rec
        ):
            raise ValueError("Missing diagnostics")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed experiment")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "state-project",
        DONE,
        ("./torch-run", "state_bridge.py"),
        (fold.DONE, s.marker(SOURCE)),
    )


if __name__ == "__main__":
    run()
