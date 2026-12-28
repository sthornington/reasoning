"""Find and excise a direction that suppresses searches in a frozen rule adapter."""

import math
from contextlib import ExitStack

import restore_web as web
import rule_split as split
from inquiry import write
from skills_probe import digest
from width_study import read

r, s, f, dl = split.r, split.s, split.f, split.dl
PARENT = split.PARENT
SEARCH, NEUTRAL, ENERGY = r.PROTECT
RANK = dl.RANK - 1
ALPHA = RANK * dl.ALPHA // dl.RANK
DONE = f.marker(SEARCH)
PANELS = ("selection", "independent")
BATCH = 8


def config():
    meta = f.checked(PARENT)
    return {
        "version": 1,
        "source": meta["source"],
        "parent": meta["sha256"],
        "layers": meta["layers"],
        "rank": RANK,
        "alpha": ALPHA,
        "catalogs": list(web.TOKENS),
        "starts": list(web.WEB),
        "batch": BATCH,
    }


def basis(pair):
    """Coordinates in an orthonormal basis of the residual update."""
    import torch

    a, b = (v.detach().cpu().double() for v in pair)
    q, upper = torch.linalg.qr(b)
    if len(a) != dl.RANK or torch.linalg.matrix_rank(upper) != dl.RANK:
        raise ValueError("Changed or deficient parent rank")
    return q, upper @ a


def margin(logits, starts=web.WEB):
    """Differentiable equivalent of restore_web.measure."""
    import torch

    z = logits.float()
    other = z.clone()
    other[:, list(starts)] = -torch.inf
    return z[:, list(starts)].amax(1) - other.amax(1)


def perturb(pair, q, matrix):
    def hook(module, args, out):
        update = dl.adapter(args[0], *pair)
        # At zero the correction has no derivative through the state. Leave
        # the existing adapter path live for gradients from earlier sites.
        coordinates = update.detach().float() @ q
        return out + update + (coordinates @ matrix @ q.T).to(out)

    return hook


def gradients(body, head, batch, sites, parent, bases):
    """Differentiate only the two means on the selection catalog."""
    import torch

    ids, (_, end) = batch
    if len(ids) != 48 or BATCH % 2 or len(ids) % BATCH:
        raise ValueError("Split evidence pairs")
    rows = torch.arange(BATCH, device=ids.device)
    chunks = zip(ids.split(BATCH), end.split(BATCH), strict=True)

    def objective(pair):
        x, pos = pair
        return margin(head(s.x.forward(body, (x, (rows, pos)))))

    return sensitivity(body, sites, parent, bases, ids.device, chunks, objective)


def sensitivity(body, sites, parent, bases, device, chunks, objective):
    import torch

    matrices = [
        torch.zeros(dl.RANK, dl.RANK, device=device, requires_grad=True) for _ in sites
    ]
    count = 0
    grads = torch.zeros(2, len(sites), dl.RANK, dl.RANK, dtype=torch.float64)
    with torch.enable_grad(), ExitStack() as stack:
        for site, pair, (q, _), matrix in zip(
            sites, parent, bases, matrices, strict=True
        ):
            hook = perturb(pair, q.to(device, dtype=torch.float32), matrix)
            stack.callback(
                body.layers[site].mlp.down_proj.register_forward_hook(hook).remove
            )
        for chunk in chunks:
            values = objective(chunk)
            if values.ndim != 1 or len(values) % 2:
                raise ValueError("Unpaired objective")
            count += len(values)
            for idx in (0, 1):
                loss = values[idx::2].sum() / 24
                partial = torch.autograd.grad(loss, matrices, retain_graph=idx == 0)
                grads[idx] += torch.stack(partial).cpu().double()
    if count != 48 or not torch.isfinite(grads).all():
        raise ValueError("Nonfinite gradients")
    return grads.transpose(0, 1)


def axes(w, grads):
    import torch

    missing, seen = grads
    diff = seen - missing
    eigenvalues, rotation = torch.linalg.eigh((diff + diff.T) / 2)
    if not eigenvalues[-1] > 0:
        raise ValueError("No predicted positive contrast change")
    quiet = int(eigenvalues.abs().argmin())
    if quiet == RANK:
        raise ValueError("Controls have coincident directions")
    _, energy = torch.linalg.eigh(w @ w.T)
    return {
        SEARCH: (rotation, RANK),
        NEUTRAL: (rotation, quiet),
        ENERGY: (energy, 0),
    }


def project(pair, coords, grads, choices=None):
    """Remove one direction per control and check its exact complement."""
    pair = tuple(v.detach().cpu() for v in pair)
    q, w = coords
    missing, seen = grads
    if choices is None:
        choices = axes(w, grads)

    def factors(space):
        a = space.T @ w
        scale = a.norm(dim=1).sqrt()
        return a / scale[:, None], (q @ space) * scale

    outputs, stats = {}, {}
    for k, (u, idx) in choices.items():
        direction = u[:, idx]
        keep = factors(u[:, [i for i in range(dl.RANK) if i != idx]])
        drop = factors(direction[:, None])
        rounded = [tuple(v.half() for v in p) for p in (keep, drop)]
        raw = split.reconstruction(pair, [keep, drop])
        error = split.reconstruction(pair, rounded)
        if not (raw < 1e-10 and error < 0.002):
            raise ValueError("Projection and complement fail reconstruction")
        outputs[k] = rounded[0]
        stats[k] = {
            "missing": -float(direction @ missing @ direction),
            "seen": -float(direction @ seen @ direction),
            "removed": float((direction @ w).square().sum() / w.square().sum()),
            "raw_error": raw,
            "error": error,
        }
    return outputs, stats


def export(gg, k, layers, params, *, rank=RANK):
    dest = f.path(k)
    alpha = rank * dl.ALPHA // dl.RANK
    dl.export(gg, dest, params, layers=layers, alpha=alpha)
    info = {
        "layers": layers,
        "alpha": alpha,
        "rank": rank,
        "sha256": f.checksum(dest),
        "bytes": dest.stat().st_size,
        "adapter_parameters": sum(v.numel() for pair in params for v in pair),
    }
    fresh = split.load(gg, k, info, "cuda")
    return info, fresh


def trial(engine, gg, body, cfg):

    sites = cfg["layers"]
    batches = web.batches(engine.tok, "cuda")
    head = engine.model.lm_head
    parent = split.load(gg, PARENT, f.checked(PARENT), "cuda")
    base = [s.x.forward(body, batch) for batch in batches]
    bases = [basis(pair) for pair in parent]
    grads = gradients(body, head, batches[0], sites, parent, bases)
    params = {k: [] for k in r.PROTECT}
    layers = []
    for site, pair, xy, g in zip(sites, parent, bases, grads, strict=True):
        updates, predictions = project(pair, xy, g)
        for k, new in updates.items():
            params[k].append(tuple(v.cuda() for v in new))
        layers.append({"site": site, "predicted": predictions})
        print("Projected", site, flush=True)

    return measure(engine, gg, body, sites, batches, base, parent, params, layers)


def measure(
    engine, gg, body, sites, batches, base, parent, params, layers, *, ranks=None
):
    import torch

    head = engine.model.lm_head
    # Freeze every file before measuring a single replication margin.
    files, loaded = {}, {}
    for k, ps in params.items():
        files[k], loaded[k] = export(
            gg, k, sites, ps, rank=RANK if ranks is None else ranks[k]
        )
    results = {}
    for name, batch, before in zip(PANELS, batches, base, strict=True):

        def evaluate(ps, batch=batch):
            with f.install(body, sites, ps):
                return s.x.forward(body, batch)

        original = evaluate(parent)
        if torch.equal(original, before):
            raise ValueError("Parent had no effect")
        panel = {
            "base": web.measure(head(before)),
            "parent": web.measure(head(original)),
        }
        for k, ps in loaded.items():
            scores = {}
            for j, site in enumerate(sites):
                single = parent.copy()
                single[j] = ps[j]
                scores[str(site)] = web.measure(head(evaluate(single)))
            full = evaluate(ps)
            if not torch.equal(full, evaluate(params[k])):
                raise ValueError(f"Deployment replay failed for {k} on {name}")
            if torch.equal(full, original) or torch.equal(full, before):
                raise ValueError(f"No distinct deployment effect for {k} on {name}")
            if not torch.equal(original, evaluate(parent)) or not torch.equal(
                before, s.x.forward(body, batch)
            ):
                raise ValueError(f"Rollback failed for {k} on {name}")
            scores["all"] = web.measure(head(full))
            panel[k] = scores
            print(name, k, "web starts", sum(scores["all"]["start"][::2]), flush=True)
        results[name] = panel
    return {"files": files, "layers": layers, "panels": results}


def validate_predictions(values):
    if set(values) != set(r.PROTECT):
        raise ValueError("Missing projection control")
    contrast = {}
    for k, v in values.items():
        if not (
            0 <= v["raw_error"] < 1e-10
            and 0 <= v["error"] < 0.002
            and 0 < v["removed"] <= 1
            and math.isfinite(v["missing"])
            and math.isfinite(v["seen"])
        ):
            raise ValueError("Invalid edited layer")
        contrast[k] = v["missing"] - v["seen"]
    if (
        max(contrast.values()) > contrast[SEARCH] + 1e-9
        or min(v["removed"] for v in values.values()) < values[ENERGY]["removed"] - 1e-9
    ):
        raise ValueError("Changed gradient or energy ranking")


def validate(cfg, data, *, methods=r.PROTECT, verify=validate_predictions, ranks=None):
    files = data["files"]
    if (
        [v["site"] for v in data["layers"]] != cfg["layers"]
        or set(files) != set(methods)
        or len({v["sha256"] for v in files.values()}) != len(files)
        or set(data["panels"]) != set(PANELS)
    ):
        raise ValueError("Missing measurement or export")
    for layer in data["layers"]:
        verify(layer["predicted"])
    for k, v in files.items():
        rank = RANK if ranks is None else ranks[k]
        count = rank * len(cfg["layers"]) * (6144 + dl.HIDDEN)
        if (
            v["rank"] != rank
            or v["alpha"] * dl.RANK != rank * dl.ALPHA
            or v["adapter_parameters"] != count
            or v["layers"] != cfg["layers"]
            or v["bytes"] != f.path(k).stat().st_size
            or not 2 * count <= v["bytes"] < 2 * (count + 4096)
            or v["sha256"] != f.checksum(f.path(k))
        ):
            raise ValueError("Changed adapter")
    for panel in data["panels"].values():
        if set(panel) != {"base", "parent", *methods}:
            raise ValueError("Unmatched parent and controls")
        web.validate_measure(panel["base"])
        web.validate_measure(panel["parent"])
        for k in methods:
            if set(panel[k]) != {"all", *map(str, cfg["layers"])}:
                raise ValueError("Missing intervention")
            for v in panel[k].values():
                web.validate_measure(v)


def checked():
    cfg = config()
    doc = read(DONE)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed search protection study")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "rule-protect",
        DONE,
        ("./torch-run", "rule_protect.py"),
        (f.marker(PARENT), s.DONE, r.marker("teacher", "train")),
    )


def execute(cfg, experiment):
    import torch

    import card_focus

    torch.set_num_threads(2)
    s.check_files(cfg["source"])
    with (
        torch.no_grad(),
        card_focus.deployed(s.t.b.SOURCE) as (engine, gg),
        s.recipient(engine, gg) as body,
    ):
        result = experiment(engine, gg, body, cfg)
    s.check_files(cfg["source"])
    return result


def run():
    cfg = config()
    result = execute(cfg, trial)
    if config() != cfg:
        raise ValueError("Changed selection inputs")
    validate(cfg, result)
    write(DONE, {"config": cfg, "digest": digest(result), "data": result})
    checked()


if __name__ == "__main__":
    run()
