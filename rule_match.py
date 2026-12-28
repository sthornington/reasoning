"""Contrast whole-command and first-token directions at matched removal energy."""

import itertools
import math

import rule_protect as p
from inquiry import write
from skills_probe import digest
from width_study import read

r, f, s = p.r, p.f, p.s
COMMAND, FLIP, MIRROR = r.MATCH
DONE = f.marker(COMMAND)
SAMPLES = "f791312ea3b14b5dbf484735919367d46a5166b796eea0d8c7d2b72f4a328eae"


def config():
    reference = p.checked()
    return {
        **p.config(),
        "match": 1,
        "reference": digest(reference),
        "targets": SAMPLES,
    }


def examples(tok):
    import card_order_fit
    import continue_command as cc
    import transfer

    questions = p.web.questions()[0]
    targets = [
        v
        for *_, (_, command, answer) in card_order_fit.lessons()
        for v in (command, answer)
    ]
    encoded = [
        transfer.encode(tok, {"system": system, "user": user, "gold": gold})
        for (system, user), gold in zip(questions, targets, strict=True)
    ]
    if (
        digest(encoded) != SAMPLES
        or digest([x for x, _ in encoded]) != p.web.TOKENS[0]
        or digest([y[:-1] for _, y in encoded[::2]]) != cc.SUFFIXES[0]
        or any(y[-1] != cc.EOS for _, y in encoded)
    ):
        raise ValueError("Changed verified responses")
    return encoded


def log_probs(logits, labels, lengths):
    import torch
    from torch.nn.functional import cross_entropy

    logp = -cross_entropy(logits, labels, reduction="none")
    return torch.stack([v.mean() for v in logp.split(lengths)])


def likelihood(engine, body, sites, parent, bases):
    rows = examples(engine.tok)

    def score(chunk):
        return log_probs(*f.predict(engine, chunk), [len(y) for _, y in chunk])

    return p.sensitivity(
        body,
        sites,
        parent,
        bases,
        "cuda",
        [rows[i : i + p.BATCH] for i in range(0, len(rows), p.BATCH)],
        score,
    )


def mirror(axis, singular):
    """All 128 reflections modulo global sign, including the unchanged axis."""
    import torch

    u, j = axis
    v = singular.T @ u[:, j]
    signs = v.new_tensor(
        [(1, *rest) for rest in itertools.product((-1, 1), repeat=len(v) - 1)]
    )
    mask = signs[(signs @ v.square()).abs().argmin()]
    reflected = singular @ (mask[:, None] * (singular.T @ u))
    if not torch.allclose(
        reflected.T @ reflected, torch.eye(len(v), dtype=v.dtype), atol=1e-10
    ):
        raise ValueError("Invalid reflected basis")
    overlap = abs(float(u[:, j] @ reflected[:, j]))
    return (reflected, j), overlap


def reflect_file(prior, xy, singular):
    """Reflect both sides of the frozen operator while fixing its parent."""
    import torch

    q, w = xy
    a, b = (v.double() for v in prior)
    basis = torch.linalg.svd(q.T @ b, full_matrices=True).U
    axis = (basis, p.RANK)
    control, cos = mirror(axis, singular)
    # If R is a reflection in the left singular basis, T = I + W^+(R-I)W
    # is the corresponding right reflection, extended by identity. RWT=W.
    change = control[0] @ basis.T - torch.eye(p.dl.RANK, dtype=w.dtype)
    shift = torch.linalg.solve(w @ w.T, change)
    out = b + q @ (change @ (q.T @ b))
    inp = a + ((a @ w.T) @ shift) @ w
    return axis, control, cos, (inp, out)


def matched(pair, xy, starts, full, prior=None):
    """Rotate the entire basis so the retained factors are balanced consistently."""
    import torch

    pair = tuple(t.detach().cpu() for t in pair)
    _, w = xy
    first = p.axes(w, starts)
    score = full.sum(0)
    complete = p.axes(w, (score, torch.zeros_like(score)))[p.SEARCH]
    singular = first[p.ENERGY][0]
    control, cos = mirror(complete, singular)
    regenerated = p.project(pair, xy, starts, {p.SEARCH: first[p.SEARCH]})[0][p.SEARCH]
    if prior is None:
        prior = regenerated
    frozen, alternate, old_cos, transformed = reflect_file(prior, xy, singular)
    choices = {
        COMMAND: complete,
        FLIP: control,
        MIRROR: alternate,
        p.SEARCH: frozen,
    }
    params, stats = p.project(pair, xy, starts, choices)
    params[p.SEARCH] = prior
    params[MIRROR] = tuple(t.half() for t in transformed)
    for k, ps in [(p.SEARCH, prior), (MIRROR, transformed)]:
        stats[k]["removed"] = p.split.reconstruction(pair, [ps]) ** 2
    stats[p.SEARCH]["rerun_error"] = p.split.reconstruction(prior, [regenerated])
    stats[p.SEARCH]["alignment"] = abs(
        float(first[p.SEARCH][0][:, -1] @ frozen[0][:, -1])
    )
    stats[p.SEARCH]["identical"] = all(
        torch.equal(a, b) for a, b in zip(prior, regenerated, strict=True)
    )
    for key, (u, j) in choices.items():
        direction = u[:, j]
        v = stats[key]
        v["likelihood"] = [-float(direction @ g @ direction) for g in full]
        v["rounded_removed"] = (
            p.split.reconstruction(tuple(t.detach().cpu() for t in pair), [params[key]])
            ** 2
        )
        v["overlap"] = cos if key in (COMMAND, FLIP) else old_cos
    return params, stats


def check_stats(stats):
    if stats.keys() != {*r.MATCH, p.SEARCH}:
        raise ValueError("Missing controls")
    for v in stats.values():
        if not (
            0 <= v["raw_error"] < 1e-10
            and 0 <= v["error"] < 0.002
            and 0 < v["removed"] <= 1
            and abs(v["removed"] - v["rounded_removed"]) < 0.001
            and 0 <= v["overlap"] < 1
            and len(v["likelihood"]) == 2
            and all(
                math.isfinite(x) for x in [*v["likelihood"], v["missing"], v["seen"]]
            )
        ):
            raise ValueError("Invalid control predictions")
    for a, b in ((COMMAND, FLIP), (p.SEARCH, MIRROR)):
        if (
            abs(stats[a]["removed"] - stats[b]["removed"]) > 1e-10
            or abs(stats[a]["rounded_removed"] - stats[b]["rounded_removed"]) > 0.001
            or stats[a]["overlap"] != stats[b]["overlap"]
        ):
            raise ValueError("Unequal removal energy")
    ref = stats[p.SEARCH]
    if not (
        math.isfinite(ref["rerun_error"])
        and 0 <= ref["alignment"] <= 1 + 1e-10
        and type(ref["identical"]) is bool
    ):
        raise ValueError("Missing gradient comparison")
    if (
        max(sum(v["likelihood"]) for v in stats.values())
        > sum(stats[COMMAND]["likelihood"]) + 1e-8
    ):
        raise ValueError("Incorrect direction selection")


def trial(engine, gg, body, cfg):
    import torch

    sites = cfg["layers"]
    batches = p.web.batches(engine.tok, "cuda")
    parent = p.split.load(gg, p.PARENT, f.checked(p.PARENT), "cuda")
    original = p.split.load(gg, p.SEARCH, f.checked(p.SEARCH), "cpu")
    base = [s.x.forward(body, b) for b in batches]
    bases = [p.basis(pair) for pair in parent]
    grads = p.gradients(body, engine.model.lm_head, batches[0], sites, parent, bases)
    full = likelihood(engine, body, sites, parent, bases)
    params = {k: [] for k in r.MATCH}
    layers = []
    for site, pair, xy, g, z, prior in zip(
        sites, parent, bases, grads, full, original, strict=True
    ):
        fresh, stats = matched(pair, xy, g, z, prior)
        check_stats(stats)
        if not all(
            torch.equal(a, b) for a, b in zip(fresh.pop(p.SEARCH), prior, strict=True)
        ):
            raise ValueError("Changed frozen reference")
        for k, ps in fresh.items():
            params[k].append(tuple(t.cuda() for t in ps))
        layers.append({"site": site, "predicted": stats})
        print("Matched", site, flush=True)
    data = p.measure(engine, gg, body, sites, batches, base, parent, params, layers)
    with f.install(body, sites, [tuple(t.cuda() for t in ps) for ps in original]):
        data["replay"] = {
            name: p.web.measure(engine.model.lm_head(s.x.forward(body, b)))
            for name, b in zip(p.PANELS, batches, strict=True)
        }
    if any(
        not torch.equal(before, s.x.forward(body, b))
        for before, b in zip(base, batches, strict=True)
    ):
        raise ValueError("Failed frozen reference rollback")
    return data


def validate(cfg, data):
    p.validate(cfg, data, methods=r.MATCH, verify=check_stats)
    reference = p.checked()
    for label, panel in data["panels"].items():
        if any(panel[k] != reference["panels"][label][k] for k in ("parent", "base")):
            raise ValueError("Changed reference probe")
        if data["replay"][label] != reference["panels"][label][p.SEARCH]["all"]:
            raise ValueError("Changed frozen projection replay")


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed matched controls")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "rule-match",
        DONE,
        ("./torch-run", "rule_match.py"),
        (p.DONE, f.marker(p.PARENT), r.marker("teacher", "train")),
    )


def run():
    cfg = config()
    data = p.execute(cfg, trial)
    if cfg != config():
        raise ValueError("Changed input files")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
