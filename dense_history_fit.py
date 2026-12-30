"""Estimate a rank-two removal of action history from the last residual."""

import math
import sys
from pathlib import Path

import dense_decision_fit as pos
import dense_offset_cut as cut
import down_lora
from binding_portable import checksum
from skills_probe import digest
from width_study import read

m, f, q = cut.m, cut.f, cut.q
ROOT = m.ROOT / "history"
REMOVE, ADD, CYCLE = ARMS = ("remove", "add", "cycle")
BASE, INDEX = "start", "indexed"
SITE, RANK = 25, 2
PARAMS = RANK * (f.H + f.B * 256)
ANCHORS = 32 * 6 + 6 * 2


def marker(k):
    return ROOT / f.marker(k).name


def path(k, arm):
    if arm not in ARMS:
        raise ValueError("Unknown history edit")
    return marker(k).with_name(k + "-" + arm + ".gguf")


def config(k):
    return {
        "layout": k,
        "code": checksum(Path(__file__)),
        "position": checksum(Path(pos.__file__)),
        "pairs": checksum(Path(pos.pos.__file__)),
        "encoder": checksum(Path(down_lora.__file__)),
        "check": read(cut.marker(k))["digest"],
        "source": read(m.e.marker(k))["digest"],
        "lessons": read(m.DONE)["config"]["lessons"],
        "site": SITE,
    }


def means(x):
    if x.ndim != 3 or x.shape[1] != 12:
        raise ValueError("Expected three matched decisions and three commands")
    return x[:, :6].reshape(len(x), 3, 2, -1).mean(dim=(0, 2))


def contrast(x):
    """The two orthonormal contrasts of three equal-weight histories."""
    import torch

    if x.ndim != 2 or len(x) != 3:
        raise ValueError("Expected a mean per setting")
    a, b, c = x
    return torch.stack(((a - b) / math.sqrt(2), (a + b - 2 * c) / math.sqrt(6)))


def norm(a, b):
    return ((a @ a.T) * (b.T @ b)).sum().sqrt()


def solve(x, residual, anchors):
    """Fit a dual basis orthogonal to protected directions before rounding."""
    import torch

    if (
        len(x) != len(residual)
        or anchors.ndim != 2
        or anchors.shape[-1] != x.shape[-1]
        or not len(anchors)
    ):
        raise ValueError("Missing protected examples")
    x, residual, anchors = (t.cpu().double() for t in (x, residual, anchors))
    inputs, targets = means(x), means(residual)
    fixed = torch.cat(
        (
            inputs.mean(0, keepdim=True),
            (x[:, :6:2] - x[:, 1:6:2]).flatten(0, 1),
            x[:, 6:].flatten(0, 1),
            anchors,
        )
    )
    if not all(torch.isfinite(t).all() for t in (fixed, inputs, targets)):
        raise ValueError("Nonfinite states")
    _, s, v = torch.linalg.svd(fixed, full_matrices=False)
    basis = v[s > s.max() * 1e-10]
    signals = contrast(inputs)
    free = signals - (signals @ basis.T) @ basis
    if torch.linalg.svdvals(free).min() <= 1e-8 * signals.norm():
        raise ValueError("No identifiable history contrast")
    a = torch.linalg.solve(free @ free.T, free)
    identity = torch.eye(RANK, dtype=a.dtype)
    error = float((signals @ a.T - identity).abs().max())
    leak = float((fixed @ a.T).abs().max())
    if not max(error, leak) < 1e-6:
        raise ValueError("Dual basis failed to reconstruct the contrasts")
    b = -contrast(targets).T
    cycle = -contrast(targets.roll(1, dims=0)).T
    if not min(float(norm(a, b)), float(norm(a, cycle))) > 0:
        raise ValueError("No output change")
    cycle *= norm(a, b) / norm(a, cycle)
    # The saved alpha is 4. The runtime multiplies B A by alpha / rank = 2.
    edits = {
        arm: (a.half().contiguous(), (matrix / 2).half().contiguous())
        for arm, matrix in ((REMOVE, b), (ADD, -b), (CYCLE, cycle))
    }
    actual = [2 * float(norm(u.double(), w.double())) for u, w in edits.values()]
    rounded = edits[REMOVE][0].double()
    stats = {
        "protected": len(fixed),
        "rank": len(basis),
        "fraction": float(free.norm() / signals.norm()),
        "error": error,
        "leak": leak,
        "saved_error": float((signals @ rounded.T - identity).abs().max()),
        "saved_leak": float((fixed @ rounded.T).abs().max()),
        "norms": actual,
    }
    if not 0 < min(actual) <= max(actual) <= 1.002 * min(actual):
        raise ValueError("Mismatched rounded controls")
    return edits, targets - targets.mean(dim=0), stats


def capture(engine, batch):
    rows, cols, _ = batch[1]
    down = q.core.layers_of(engine)[SITE].mlp.down_proj
    norm_layer = q.core.backbone_of(engine).norm
    values = []

    def save(_mod, args):
        values.append(args[0][rows, cols].float().cpu())

    with (
        down.register_forward_pre_hook(save),
        norm_layer.register_forward_pre_hook(save),
    ):
        q.forward(engine, batch)
    if len(values) != 2 or [v.shape[-1] for v in values] != [256 * f.B, f.H]:
        raise ValueError("Unexpected activation shape")
    return values


def learn(engine, train):
    import torch

    xs, states, guards = [], [], []
    for step, tool in zip(train, m.d.batches(engine, train, m.TOKENS), strict=True):
        x, y = capture(engine, tool)
        xs.append(x)
        states.append(y)
        examples = [
            example
            for kind, group in step.items()
            if kind != "tools"
            for event in pos.pos.events(kind, group)
            for example in pos.task(group, event, "answer")
        ]
        guards.append(capture(engine, q.pack(engine, examples))[0])
    if sum(map(len, guards)) != ANCHORS or len(xs) != f.STEPS:
        raise ValueError("Missing task anchors")
    return solve(torch.stack(xs), torch.stack(states), torch.cat(guards))


def indexed(engine, held, delta):
    """Subtract the training history means at the six supplied verdict sites."""
    layer = q.core.backbone_of(engine).norm
    result = []
    for batch in held:
        rows, cols, _ = batch[1]

        def remove(_mod, args, i=rows[:6], j=cols[:6]):
            y = args[0].clone()
            correction = delta.repeat_interleave(2, dim=0).to(y.device).float()
            y[i, j] = (y[i, j].float() - correction).to(y)
            return (y, *args[1:])

        with layer.register_forward_pre_hook(remove):
            result.extend(m.d.collect(engine, [batch], m.TOKENS))
    return result


def measure(engine, held, factors):
    with q.fit.attach(engine, [SITE], [factors]):
        return m.d.collect(engine, held, m.TOKENS)


def records(k, file=None, verify=False):
    data = m.c.load(file or marker(k), config(k))
    if (
        set(data["scores"]) != {BASE, INDEX, *ARMS}
        or set(data["files"]) != set(ARMS)
        or len({v["sha"] for v in data["files"].values()}) != len(ARMS)
    ):
        raise ValueError("Incomplete history trial")
    for rows in data["scores"].values():
        m.validate(rows, f.CHECKS)
    for arm, info in data["files"].items():
        dest = path(k, arm)
        if (
            not PARAMS * 2 < dest.stat().st_size == info["bytes"] < PARAMS * 2 + 4096
            or verify
            and checksum(dest) != info["sha"]
        ):
            raise ValueError("Changed history update")
    stats = data["stats"]
    if (
        stats["protected"] != 1 + 9 * f.STEPS + ANCHORS
        or not 2 <= stats["rank"] <= stats["protected"]
        or not 0 < stats["fraction"] <= 1.000001
        or not 0 <= max(stats["leak"], stats["error"]) < 1e-6
        or not all(
            math.isfinite(z)
            for z in (stats["saved_leak"], stats["saved_error"], *stats["norms"])
        )
    ):
        raise ValueError("Invalid constraint check")
    return data


def main(k):
    import torch

    if marker(k).exists():
        return records(k, verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(k)
    source = cut.records(k)["probes"][cut.BF][m.C]
    train, check = f.lessons(True)
    if digest([train, check]) != cfg["lessons"]:
        raise ValueError("Changed lesson split")
    gg, engine = f.d.load_parent()
    original = q.m.base.fingerprint(engine.model)
    book = m.book(gg, k, m.C)
    held = m.d.batches(engine, check, m.TOKENS)
    scores, files = {}, {}
    with torch.no_grad(), m.r.trade.b.f.apply(engine, book, [], sites=[]):
        scores[BASE] = m.d.collect(engine, held, m.TOKENS)
        if scores[BASE] != source or down_lora.ALPHA / down_lora.RANK != 2:
            raise ValueError("Source deployment did not replay")
        params, means_delta, stats = learn(engine, train)
        print("Verified projected fit", k, stats, flush=True)
        scores[INDEX] = indexed(engine, held, means_delta)
        if m.d.collect(engine, held, m.TOKENS) != source:
            raise ValueError("Indexed intervention did not roll back")
        for arm, (a, b) in params.items():
            factors = (a.cuda(), b.cuda())
            scores[arm] = measure(engine, held, factors)
            dest = path(k, arm)
            (reloaded,) = down_lora.export(gg, dest, [factors], layers=[SITE], alpha=4)
            if (
                any(
                    not torch.equal(x, y)
                    for x, y in zip(factors, reloaded, strict=True)
                )
                or measure(engine, held, reloaded) != scores[arm]
                or m.d.collect(engine, held, m.TOKENS) != source
            ):
                raise ValueError("Rounded intervention or rollback failed")
            files[arm] = {"sha": checksum(dest), "bytes": dest.stat().st_size}
            print("Verified history edit", k, arm, m.metrics(scores[arm]), flush=True)
    if original != q.m.base.fingerprint(engine.model) or cfg != config(k):
        raise ValueError("Source or training setup changed")
    m.c.save(
        marker(k),
        cfg,
        {"scores": scores, "files": files, "stats": stats},
        lambda tmp: records(k, tmp, True),
    )


def job(k):
    from campaign import Work

    return Work(
        "history-fit-" + k,
        marker(k),
        ("./torch-run", "dense_history_fit.py", k),
        (cut.marker(k), m.e.marker(k)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main(*sys.argv[1:])
