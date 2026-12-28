"""Fit actual next-token margins in an existing packed final FFN projection."""

import argparse
import math

import evidence_scales as s
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, p, pg = s.t, s.p, s.pg
SOURCES = {g: s.r.source(g) for g in s.ARMS} | {
    "wide": pg.base(24),
    "small": pg.base(14),
}
STEPS = 3
STEP = 0.75
GOAL = 1.0
CAP = 2.0


def keys(guide):
    n, _ = t.role(SOURCES[guide])
    prefix = {"14B": "cmd", "8B": "ecmd", "wide": "localcmd", "small": "localcmd"}[
        guide
    ]
    return [f"track-{n}-{prefix}{tag}" for tag in ("all", "start")]


def owner(k):
    return next(g for g in SOURCES if k in keys(g))


def marker(guide):
    if guide not in SOURCES:
        raise ValueError("Unknown command experiment")
    return t.ROOT / f"command-margin-{guide}.json"


def config(guide):
    base = SOURCES[guide]
    n, _ = t.role(base)
    prior = t.checked(base)
    return {
        **t.spec(n),
        "margin_trial": 1,
        "base": prior["sha256"],
        "plan": digest(prior["drop"]),
        "arms": keys(guide),
        "guard": p.TOKENS,
        "commands": p.f.a.TOKENS,
        "panels": [s.w.TOKENS, digest(s.fresh())],
        "layer": s.LAYER,
        "steps": STEPS,
        "fraction": STEP,
        "goal": GOAL,
        "cap": CAP,
        "bound": pg.BOUND,
        "ridge": s.RIDGE,
    }


def opening(layout, labels):
    import torch

    lengths = labels.new_tensor([v[0] for v in layout])
    if (lengths < 1).any() or int(lengths.sum()) != len(labels):
        raise ValueError("Invalid position layout")
    mask = torch.zeros_like(labels, dtype=torch.bool)
    mask[lengths.cumsum(0) - lengths] = True
    return mask


def margins(logits, labels, active, reference=None):
    """Re-evaluate the current competitor only where a new decision is requested."""
    import torch

    if (
        logits.ndim != 2
        or len(logits) != len(labels)
        or labels.shape != active.shape
        or logits.shape[1] < 2
    ):
        raise ValueError("Unaligned command positions")
    rows = torch.arange(len(labels), device=labels.device)
    detached = logits.detach()
    first = detached.argmax(dim=1)
    top = detached.topk(2, dim=1).indices

    def rival(choice):
        return torch.where(top[:, 0] == choice, top[:, 1], top[:, 0])

    if reference is None:
        runner = rival(first)
        reference = first, runner, detached[rows, first] - detached[rows, runner]
    old, other, initial = reference
    chosen = torch.where(active, labels, old)
    competitor = torch.where(active, rival(labels), other)
    margin = logits[rows, chosen] - logits[rows, competitor]
    requested = torch.where(
        active, (GOAL - margin.detach()).clamp(0, CAP), initial - margin.detach()
    )
    return margin, requested, reference


def linearize(engine, batch, labels, active, original, reference):
    import torch

    _, (ii, jj) = batch
    layer = t.core.layers_of(engine)[s.LAYER].mlp.down_proj
    record = []

    def capture(module, args, out):
        dest = out.detach().requires_grad_(True)
        record.append((args[0][ii, jj].detach(), dest))
        return dest

    handle = layer.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            logits = s.writer.logits(engine, batch)
            ((inputs, dest),) = record
            if len(set(zip(ii.tolist(), jj.tolist(), strict=True))) != len(labels):
                raise ValueError("Repeated prefix position")
            gaps, request, ref = margins(logits, labels, active, reference)
            grad = torch.autograd.grad(gaps.sum(), dest)[0][ii, jj].float()
    finally:
        handle.remove()
    # Only the pointwise final normalization and output head follow this site.
    parts = t.contributions(inputs, original, t.b.BLOCK).permute(1, 2, 0)
    return (parts * grad.unsqueeze(-1)).flatten(1), request, ref


def adjust(jac, requested, current):
    import torch

    if (
        jac.ndim != 2
        or requested.shape != (len(jac),)
        or current.shape != (jac.shape[1],)
    ):
        raise ValueError("Misaligned ridge system")
    gram = jac @ jac.T
    scale = gram.diagonal().mean()
    if not 0 < scale < math.inf:
        raise ValueError("Invalid sensitivity")
    gram.diagonal().add_(s.RIDGE * scale)
    rhs = requested + jac @ current
    new = (
        jac.T
        @ torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(gram)).flatten()
    )
    step = torch.lerp(current, new, STEP).clamp(-pg.BOUND, pg.BOUND)
    if not torch.isfinite(step).all():
        raise ValueError("Invalid scale fit")
    return step


def fit(engine, tensor, fold, all_tokens):
    import torch

    import bit_tensors

    reason, commands = fold
    targets = []
    for group, enabled in ((commands, True), (reason, False)):
        for batch, labels, layout in group:
            active = opening(layout, labels)
            if not enabled:
                active.fill_(False)
            elif all_tokens:
                active.fill_(True)
            targets.append((batch, labels, active))
    weight = t.core.layers_of(engine)[s.LAYER].mlp.down_proj.weight
    original = weight.detach().clone()
    shape = (len(weight), weight.shape[1] // t.b.BLOCK)
    current = weight.new_zeros(math.prod(shape), dtype=torch.float32)
    refs = [None] * len(targets)
    history = []
    try:
        for _ in range(STEPS):
            slopes, shifts = [], []
            for j, (batch, labels, active) in enumerate(targets):
                jac, y, refs[j] = linearize(
                    engine, batch, labels, active, original, refs[j]
                )
                slopes.append(jac)
                shifts.append(y)
            current = adjust(torch.cat(slopes), torch.cat(shifts), current)
            gain = 1 + current.reshape(shape).cpu()
            packed = pg.replace_scales(tensor.data, gain.numpy())
            weight.copy_(
                bit_tensors.decode(tensor._replace(data=packed), weight.device)
            )
            measurement = p.measure(engine, fold)
            history.append([float(current.square().mean().sqrt()), measurement])
            print(
                "All positions" if all_tokens else "Openings",
                len(history),
                [len(a) for a in p.metrics(measurement)[1]],
                flush=True,
            )
        return gain, history
    finally:
        weight.copy_(original)


def verify(guide, doc):
    cfg = config(guide)
    base = SOURCES[guide]
    data = doc["data"]
    if (
        doc["config"] != cfg
        or set(data) != {base, *keys(guide)}
        or digest(data) != doc["digest"]
        or data[base]["sha256"] != cfg["base"]
        or len({v["sha256"] for v in data.values()}) != len(data)
    ):
        raise ValueError("Stale or duplicated command trial")
    if guide in s.ARMS:
        prior = read(s.marker(guide))
        if (
            prior["digest"] != digest(prior["data"])
            or data[base] != prior["data"][base]
        ):
            raise ValueError("Changed starting file or measurements")
    for k, entry in data.items():
        if (
            t.path(k).stat().st_size != cfg["bytes"]
            or len(entry["physical"]) != 2
            or len(entry["panels"]) != 2
        ):
            raise ValueError("Incomplete command trial")
        for rec in entry["physical"]:
            p.metrics(rec)
        for panel in entry["panels"]:
            s.summary(panel["own"])
            if k != base:
                s.summary(panel["other"])
        if k != base:
            rounds = entry["history"]
            if (
                len(rounds) != STEPS
                or rounds[-1][1] != entry["physical"][0]
                or not 0 < entry["changed"] <= t.b.f.HIDDEN * t.role(k)[0]
            ):
                raise ValueError("Incomplete or mismatched fit replay")
            for rms, record in rounds:
                if not 0 < rms <= pg.BOUND:
                    raise ValueError("Invalid adjustment")
                p.metrics(record)
    return data


def checked(k):
    guide = owner(k)
    doc = read(marker(guide))
    entry = verify(guide, doc)[k]
    return {**doc["config"], **entry}


def job(guide):
    from campaign import Work

    deps = [t.receipt(SOURCES[guide])]
    if guide in s.ARMS:
        deps.append(s.marker(guide))
    return Work(
        "command-margin-" + guide,
        marker(guide),
        ("./torch-run", "command_margin.py", guide),
        tuple(deps),
    )


def run(guide):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(guide)
    base = SOURCES[guide]
    src = t.path(base)
    drops = t.checked(base)["drop"]

    def validate():
        if (
            checksum(src) != cfg["base"]
            or checksum(t.b.o.path(t.b.SOURCE)) != cfg["parent"]
        ):
            raise ValueError("Changed source")

    validate()
    data = {}
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        folds = p.prepare(engine)
        panels = [
            s.w.encode(engine.tok)[0],
            s.w.s.u.a.s.live.pr.tokenize(engine.tok, s.fresh())["direct"],
        ]

        def physical():
            return [p.measure(engine, f) for f in folds]

        before = p.measure(engine, folds[0])
        with s.writer.decoded(engine, gg, src, drops, True):
            prior = physical()
            originals = [s.w.measure(engine, seq) for seq in panels]
            data[base] = {
                "sha256": cfg["base"],
                "physical": prior,
                "panels": [{"own": v} for v, _ in originals],
            }
            name = t.b.f.o.names(s.LAYER)[-1]
            (tensor,) = (v for v in gg.GGUFReader(str(src)).tensors if v.name == name)
            if int(tensor.tensor_type) != t.b.f.Q3:
                raise ValueError("Wrong layer format")
            learned = []
            for all_tokens in (True, False):
                learned.append(fit(engine, tensor, folds[0], all_tokens))
                if physical() != prior:
                    raise ValueError("Training rollback failed")

        for k, (gain, history) in zip(keys(guide), learned, strict=True):
            sha, counts = pg.export(
                gg, src, k, [None] * s.LAYER + [gain], cfg, only=s.LAYER
            )
            with s.writer.decoded(
                engine, gg, t.path(k), drops, True, edited_down=s.LAYER
            ):
                checks = physical()
                if checks[0] != history[-1][1]:
                    raise ValueError("Packed training replay mismatch")
                data[k] = {
                    "sha256": sha,
                    "history": history,
                    "changed": counts[0],
                    "physical": checks,
                    "panels": s.measure_edit(engine, panels, originals),
                }
                print(
                    k, counts[0], [len(v) for v in p.metrics(checks[1])[1]], flush=True
                )
            if checksum(t.path(k)) != sha or p.measure(engine, folds[0]) != before:
                raise ValueError("Source replay failed")
    validate()
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(guide, doc)
    write(marker(guide), doc)
    checked(keys(guide)[0])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("guide", choices=SOURCES)
    run(cli.parse_args().guide)
