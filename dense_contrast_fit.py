"""Supervise a fixed-size compact adapter with swap-validated decision contrasts."""

import math
import sys
from pathlib import Path

import dense_contrast as d
from binding_portable import checksum
from width_study import read

f, q, r, c = d.f, d.q, d.r, d.c
ROOT = d.ROOT / "fits"
ANSWERS, DIRECT, REVERSE = ARMS = ("answers", "matched", "opposite")


def marker(k):
    if k not in f.LAYOUTS:
        raise ValueError("Unknown layout")
    return ROOT / (k + ".json")


def adapter(k, arm):
    marker(k)
    if arm not in ARMS:
        raise ValueError("Unknown method")
    return ROOT / (k + "-" + arm + ".gguf")


def config(k):
    marker(k)
    return {
        "driver": checksum(Path(__file__)),
        "source": read(d.DONE)["digest"],
        "lessons": d.config()["data"],
        "start": f.records()["files"][f.key(k, f.LIVE)],
        "base": f.p.files()["files"][k]["model"],
        "methods": list(ARMS),
        "rate": r.RATE,
        "layout": k,
    }


def targets():
    import torch

    scores = torch.tensor(d.records()["scores"], device="cuda")
    axes = torch.load(d.BANK, map_location="cpu", weights_only=True).cuda()
    base, swap, control, delta = scores.unbind(-1)
    keep = d.passes(base, swap, control)
    if axes.shape != (len(scores), 8, q.m.HIDDEN) or not torch.allclose(
        axes.norm(dim=-1), torch.ones_like(base)
    ):
        raise ValueError("Invalid directions")
    if not keep[: d.STEPS].any():
        raise ValueError("No training pairs passed")
    return [
        [(a[:6], b[:6], m[:6]), (a[6:], b[6:], m[6:])]
        for a, b, m in zip(axes, delta, keep, strict=True)
    ]


def penalty(method, projection, delta, mask):
    import torch.nn.functional as F

    sign = {ANSWERS: 0, DIRECT: 1, REVERSE: -1}[method]
    if not sign:
        return projection.new_zeros(())
    scale = delta.abs().clamp_min(1.0)
    cost = F.smooth_l1_loss(projection / scale, sign * delta / scale, reduction="none")
    return (cost * mask).mean()


def step_data(engine, kind, group, ref):
    import torch

    axis = ref[0]
    batch = q.pack(engine, group)
    idx = torch.tensor(d.pairs(group, kind), device=batch[0].device).T
    left, p, right, t = idx[:4]
    values = []

    def capture(module, args, result):
        h = result[0] if isinstance(result, tuple) else result
        difference = h[left, p].float() - h[right, t].float()
        values.append((difference * axis).sum(-1))

    with q.core.layers_of(engine)[d.SITE].register_forward_hook(capture):
        logits = q.forward(engine, batch)
    (projection,) = values
    return logits, batch[1], projection


def train(engine, prior, method, batches, refs):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(q.m.SEED)
    params = [
        tuple(torch.nn.Parameter(v.detach().float().clone()) for v in pair)
        for pair in prior
    ]
    flat = [v for ab in params for v in ab]
    opt = torch.optim.AdamW(
        flat, lr=r.RATE, betas=(0.9, 0.98), weight_decay=0, fused=True
    )
    history = []
    with torch.enable_grad(), q.fit.attach(engine, r.anchor.SITES, params):
        for n, (step, targets) in enumerate(zip(batches, refs, strict=True), 1):
            opt.param_groups[0]["lr"] = (
                r.RATE
                * min(n / 5, 1)
                * (0.55 + 0.45 * math.cos(math.pi * n / len(batches)))
            )
            opt.zero_grad(set_to_none=True)
            row = []
            for kind, group, ref in zip(r.SLOTS, step, targets, strict=True):
                logits, (_, _, labels), projection = step_data(engine, kind, group, ref)
                aux = penalty(method, projection, *ref[1:])
                weights = logits.new_tensor(
                    [v for _, y in group for v in q.fit.weights(y, kind == "puzzles")]
                )
                loss = (
                    F.cross_entropy(logits, labels, reduction="none") * weights
                ).sum() / len(group)
                ((loss + aux) / 2).backward()
                row.extend([loss.item(), aux.item()])
                del logits, loss, aux, projection
            torch.nn.utils.clip_grad_norm_(flat, 1, error_if_nonfinite=True)
            opt.step()
            history.append(row)
            if n in (1, 8, 16, 24, 32):
                print("Fit", method, n, *[round(x, 5) for x in row], flush=True)
    return [(a.detach().half(), b.detach().half()) for a, b in params], history


def diagnose(engine, params, batches, refs):
    rows = []
    with q.fit.attach(engine, r.anchor.SITES, params):
        for step, targets in zip(batches, refs, strict=True):
            scores = []
            for kind, group, ref in zip(r.SLOTS, step, targets, strict=True):
                logits, (who, pos, labels), projection = step_data(
                    engine, kind, group, ref
                )
                correct = logits.argmax(1).eq(labels)
                for n, (i, p, j, t, _, _) in enumerate(d.pairs(group, kind)):
                    both = ((who == i) & (pos == p)) | ((who == j) & (pos == t))
                    if both.sum().item() != 2:
                        raise ValueError("Missing decisions")
                    scores.append(
                        [
                            bool(correct[both].all()),
                            bool(correct[(who == i) | (who == j)].all()),
                            projection[n].item(),
                        ]
                    )
                del logits
            rows.append(scores)
    return rows


def validate_check(rows):
    if len(rows) != d.CHECKS or any(
        len(step) != 8
        or any(
            type(a) is not bool
            or type(b) is not bool
            or b
            and not a
            or not math.isfinite(x)
            for a, b, x in step
        )
        for step in rows
    ):
        raise ValueError("Missing held pair")


def validate(data, start):
    validate_check(data["prior"])
    if set(data["files"]) != set(ARMS):
        raise ValueError("Missing control")
    hashes = {start}
    for method, item in data["files"].items():
        if item["sha256"] in hashes:
            raise ValueError("Repeated fit")
        hashes.add(item["sha256"])
        validate_check(item["held"])
        hist = item["losses"]
        if len(hist) != d.STEPS or any(
            len(z) != 4
            or not all(0 <= v < math.inf for v in z)
            or method == ANSWERS
            and z[1::2] != [0, 0]
            for z in hist
        ):
            raise ValueError("Invalid training history")
        if hist[0][::2] != data["files"][ANSWERS]["losses"][0][::2]:
            raise ValueError("Unequal initialization")


def records(k, file=None):
    cfg = config(k)
    data = c.load(file or marker(k), cfg)
    validate(data, cfg["start"])
    size = f.records()["bytes"]
    for m, v in data["files"].items():
        path = adapter(k, m)
        if path.stat().st_size != size or checksum(path) != v["sha256"]:
            raise ValueError("Deployed adapter changed")
    return data


def fit(k):
    import torch

    if marker(k).exists():
        return records(k)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(k)
    train_set, held = d.lessons(True)
    if d.digest((train_set, held)) != cfg["lessons"]:
        raise ValueError("Different training examples")
    refs = targets()
    gg, engine = d.load_parent()
    before = q.m.base.fingerprint(engine.model)
    prior_file = f.path(k, f.LIVE)
    if checksum(prior_file) != cfg["start"] or f.p.verify(k)["model"] != cfg["base"]:
        raise ValueError("Different starting files")
    prior = r.factors(gg, prior_file, {"widths": [f.f.WIDTH] * 26})
    book = q.m.base.decode(gg, f.p.paths(k)[0], cfg["base"])
    files = {}

    def check(params):
        return diagnose(engine, params, held, refs[d.STEPS :])

    with torch.no_grad(), r.trade.b.f.apply(engine, book, [], sites=[]):
        base = check(prior)
        for method in ARMS:
            fitted, losses = train(engine, prior, method, train_set, refs[: d.STEPS])
            expected = check(fitted)
            out = adapter(k, method)
            reloaded = q.fit.down_lora.export(
                gg, out, fitted, layers=r.anchor.SITES, alpha=8
            )
            if check(reloaded) != expected or check(prior) != base:
                raise ValueError("Reload or restoration changed")
            files[method] = {
                "sha256": checksum(out),
                "losses": losses,
                "held": expected,
            }
            print("Verified", k, method, flush=True)
    if (
        q.m.base.fingerprint(engine.model) != before
        or checksum(prior_file) != cfg["start"]
    ):
        raise ValueError("Original model changed")
    c.save(
        marker(k), cfg, {"prior": base, "files": files}, lambda path: records(k, path)
    )


def job(k):
    from campaign import Work

    return Work(
        "contrast-fit-" + k,
        marker(k),
        ("./torch-run", "dense_contrast_fit.py", k),
        (d.DONE, f.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit(*sys.argv[1:])
