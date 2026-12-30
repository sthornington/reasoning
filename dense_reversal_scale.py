"""Recover opposite decisions through static edits to layer 25 scale fields."""

import math
import sys
from pathlib import Path

import dense_scale_export as e
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, q, c, r, p = e.fit, e.q, e.c, e.r, e.p
ROOT = f.ROOT / "verdict"
DIRECT, CENTER, ROTATE = ARMS = ("directed", "center", "rotate")
CHOICES = (2, 4, 5)
OPEN = (0, 1, 3)
PENALTY, GOAL, LIMIT = 0.01, 2.0, 0.15


def marker(k):
    return ROOT / f.marker(k).name


def path(k, arm):
    if arm not in ARMS:
        raise ValueError("Unknown verdict edit")
    return marker(k).with_name(k + "-" + arm + ".gguf")


def config(k):
    return {
        "code": checksum(Path(__file__)),
        "export": read(e.marker(k))["digest"],
        "fit": read(f.marker(k))["digest"],
        "encoder": checksum(Path(e.__file__)),
        "lessons": f.config(k)["pairs"],
        "layout": k,
        "ridge": PENALTY,
        "target": GOAL,
        "cap": LIMIT,
    }


def ordered(group, tokens):
    """Put each verdict pair in canonical token order. Stable actions come last."""
    if len(group) != 12 or len(tokens) != 2 or len(set(tokens)) != 2:
        raise ValueError("Unmatched tool choices")
    out = []
    for i in (*CHOICES, *OPEN):
        a, b = group[i], group[i + 6]
        if a[0] == b[0] or a[1][1:] != b[1][1:]:
            raise ValueError("Underlying record changed")
        if i in CHOICES:
            if {a[1][0], b[1][0]} != set(tokens):
                raise ValueError("Missing opposite verdicts")
            if a[1][0] != tokens[0]:
                a, b = b, a
        elif a[1] != b[1] or a[1][0] in tokens:
            raise ValueError("Unstable command")
        out.extend([(x, y[:1]) for x, y in (a, b)])
    return out


def batches(engine, steps, tokens):
    return [q.pack(engine, ordered(s["tools"], tokens)) for s in steps]


def project(z, weights, readout, denominator):
    """Resolve a dot product by output row and input block before scaling."""
    import torch

    if weights.shape != (len(readout), z.shape[1] * z.shape[2]) or len(
        denominator
    ) != len(z):
        raise ValueError("Unexpected contribution shape")
    blocks = torch.einsum(
        "nbi,hbi->nhb", z, weights.reshape(len(readout), *z.shape[1:])
    )
    expected = z.flatten(1) @ weights.T
    error = (blocks.sum(2) - expected).norm() / expected.norm().clamp_min(1e-12)
    if not 0 <= float(error) < 1e-4 or not (denominator > 0).all():
        raise ValueError("Activation decomposition did not replay")
    return blocks * readout[None, :, None] / denominator[:, None, None], float(error)


def design(features, margins):
    """A pair has two independent targets, its midpoint and signed contrast."""
    import torch

    if (
        features.ndim != 3
        or features.shape[:2] != margins.shape
        or features.shape[1] != 12
    ):
        raise ValueError("Invalid paired design")

    def halves(z):
        a, b = z[:, :6:2], z[:, 1:6:2]
        return (a + b) / 2, (a - b) / 2

    x, dx = halves(features)
    y, dy = halves(margins)
    m = torch.cat((x, dx, features[:, 6:]), 1).flatten(0, 1)
    goal = torch.zeros((*margins.shape, 2), dtype=m.dtype, device=m.device)
    goal[:, :3] = -y.unsqueeze(-1)
    goal[:, 3:6, 0] = GOAL - dy
    return m, goal.reshape(-1, 2)


def solve(features, margins, mask):
    import torch

    if tuple(features.shape[2:]) != tuple(mask.shape) or int(mask.sum()) < 2:
        raise ValueError("Wrong shared groups")
    m, goals = design(features[:, :, mask].double(), margins.double())
    gram = m @ m.T
    penalty = gram.diag().mean() * PENALTY
    if not penalty > 0:
        raise ValueError("No activation variation")
    gram.diagonal().add_(penalty)
    edits = (m.T @ torch.linalg.solve(gram, goals)).clamp(-LIMIT, LIMIT)
    result = {}
    for idx, arm in enumerate((DIRECT, CENTER)):
        delta = torch.zeros_like(mask, dtype=torch.float32)
        delta[mask] = edits[:, idx].float()
        result[arm] = delta
    if not torch.equal(mask, mask[:1].expand_as(mask)):
        raise ValueError("Inconsistent row masks")
    ids = mask[0]
    alt = result[DIRECT].clone()
    alt[:, ids] = alt[:, ids].roll(int(ids.sum()) // 2, 1)
    result[ROTATE] = alt
    if not torch.equal(alt.sort().values, result[DIRECT].sort().values):
        raise ValueError("Unmatched rotation")
    return result


def collect(engine, batches, tokens, capture=False):
    from contextlib import ExitStack

    import torch

    norm = q.core.backbone_of(engine).norm
    down = q.core.layers_of(engine)[-1].mlp.down_proj
    weight = down.weight.float()
    a, b = engine.model.lm_head.weight[list(tokens)].float()
    readout = (a - b) * norm.weight.float()
    states = []
    diffs = []
    results = []
    errors = []
    for batch in batches:
        rows, cols, labels = batch[1]
        pre, post = [], []

        def tap(store, rows=rows, cols=cols):
            def hook(module, args):
                store.append(args[0][rows, cols].float())

            return hook

        with ExitStack() as ctx:
            if capture:
                ctx.enter_context(down.register_forward_pre_hook(tap(pre)))
                ctx.enter_context(norm.register_forward_pre_hook(tap(post)))
            logits = q.forward(engine, batch)
        z = logits[:, tokens[0]] - logits[:, tokens[1]]
        hits = logits.argmax(1) == labels
        if not torch.isfinite(z).all() or len(z) != 12:
            raise ValueError("Changed comparison")
        results.append([z.tolist(), hits.tolist(), logits.argmax(1).tolist()])
        if capture:
            (x,), (h,) = pre, post
            eps = getattr(norm, "variance_epsilon", None)
            if eps is None:
                eps = engine.model.config.rms_norm_eps
            scale = (h.square().mean(1) + eps).sqrt()
            feat, err = project(x.reshape(12, f.B, 256), weight, readout, scale)
            errors.append(err)
            states.append(feat)
            diffs.append(z)
    if capture:
        return torch.stack(states), torch.stack(diffs), max(errors)
    return results


def stats(results):
    n, win, correct, cmds_ok = 0, 0, 0, 0
    mean, diff = 0.0, 0.0
    for logits, hits, _ in results:
        for i in range(0, 6, 2):
            u, v = logits[i : i + 2]
            n += 1
            win += int(u > v)
            correct += int(hits[i] and hits[i + 1])
            mean += abs(u + v) / 2
            diff += (u - v) / 2
            cmds_ok += int(hits[i + 6] and hits[i + 7])
    return [n, win, correct, cmds_ok, mean / n, diff / n]


def records(k, file=None):
    data = c.load(file or marker(k), config(k))
    if (
        set(data["files"]) != set(ARMS)
        or set(data["probes"]) != {e.OWN, *ARMS}
        or not 0 <= data["error"] < 1e-4
        or len({item["sha256"] for item in data["files"].values()}) != len(ARMS)
    ):
        raise ValueError("Invalid verdict result")
    for arm, info in data["files"].items():
        file = path(k, arm)
        if (
            file.stat().st_size != p.SIZE
            or checksum(file) != info["sha256"]
            or not 0 < info["edited"] <= 22 * f.H
            or not 0 < info["rms"] <= LIMIT + 1e-6
        ):
            raise ValueError("Changed scale fields")
    for probes in data["probes"].values():
        if len(probes) != f.CHECKS:
            raise ValueError("Incomplete diagnostic")
        for margins, hits, top in probes:
            if (
                not len(margins) == len(hits) == len(top) == 12
                or any(type(x) is not bool for x in hits)
                or any(not math.isfinite(x) for x in margins)
                or any(type(x) is not int or not 0 <= x < 131072 for x in top)
            ):
                raise ValueError("Invalid probe score")
    return data


def main(k):
    import torch

    if marker(k).exists():
        return records(k)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(k)
    f.checked(k)
    export = e.records(k)
    sets = f.lessons(True)
    if digest(sets) != cfg["lessons"]:
        raise ValueError("Changed lessons")
    train, held = sets
    tokens = tuple(sorted({train[0]["tools"][j][1][0] for j in (2, 8)}))
    gg, engine = f.d.load_parent()
    original = q.m.base.fingerprint(engine.model)
    learn, check = [batches(engine, s, tokens) for s in (train, held)]
    bare = q.m.base.decode(gg, p.paths(k)[0], p.verify(k)["model"])
    own = q.m.base.decode(gg, e.path(k, e.OWN), export["files"][e.OWN]["sha256"])
    coeff, base = f.pieces(bare[f.layer_name(f.N - 1)])
    start = e.interventions(k)[e.OWN].cuda()
    mask = f.mask(k)[-1].expand(f.H, -1)
    if int(mask.sum()) != 22 * f.H:
        raise ValueError("Changed shared last layer")
    probes, files = {}, {}
    with torch.no_grad(), r.trade.b.f.apply(engine, own, [], sites=[]):
        down = q.core.layers_of(engine)[-1].mlp.down_proj
        prior = down.weight.clone()
        if not torch.equal(f.matrix(coeff, base, start[-1], prior.dtype), prior):
            raise ValueError("Starting scales changed")
        features, margins, error = collect(engine, learn, tokens, capture=True)
        edits = solve(features, margins, mask)
        probes[e.OWN] = collect(engine, check, tokens)
        for arm, delta in edits.items():
            gains = start.clone()
            gains[-1].mul_(1 + delta)
            current = f.matrix(coeff, base, gains[-1], prior.dtype)
            if not torch.equal(gains[-1][~mask], start[-1][~mask]):
                raise ValueError("Unshared edit")
            changed = int(
                ((base * gains[-1]).half() != (base * start[-1]).half()).sum()
            )
            try:
                down.weight.copy_(current)
                probes[arm] = collect(engine, check, tokens)
            finally:
                down.weight.copy_(prior)
            if collect(engine, check, tokens) != probes[e.OWN]:
                raise ValueError("Original output did not return")
            files[arm] = {
                **e.write_file(gg, k, path(k, arm), gains.cpu()),
                "edited": changed,
                "rms": float(delta[mask].double().square().mean().sqrt()),
            }
            print("Intervention", k, arm, changed, stats(probes[arm]), flush=True)
    for arm, info in files.items():
        book = q.m.base.decode(gg, path(k, arm), info["sha256"])
        with torch.no_grad(), r.trade.b.f.apply(engine, book, [], sites=[]):
            if collect(engine, check, tokens) != probes[arm]:
                raise ValueError("Failed physical intervention replay")
    with torch.no_grad(), r.trade.b.f.apply(engine, own, [], sites=[]):
        if collect(engine, check, tokens) != probes[e.OWN]:
            raise ValueError("Failed file rollback")
    if cfg != config(k) or q.m.base.fingerprint(engine.model) != original:
        raise ValueError("Changed experiment")
    c.save(
        marker(k),
        cfg,
        {"probes": probes, "files": files, "error": error},
        lambda file: records(k, file),
    )
    print("Verified last layer", k, error, flush=True)


def job(k):
    from campaign import Work

    return Work(
        "verdict-scales-" + k,
        marker(k),
        ("./torch-run", "dense_reversal_scale.py", k),
        (f.marker(k), e.marker(k)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main(*sys.argv[1:])
