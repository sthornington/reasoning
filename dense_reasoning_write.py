"""Fit and install a teacher-directed change to a single 3B feed-forward projection."""

import hashlib
import math
import sys
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import dense_reasoning_rank as r
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

b = r.b
SCRIPT = Path(__file__)
ROOT = r.ROOT / "single-site"
DONE = ROOT / "checked.json"
SITE = 18
MATCH, REVERSE, SCRAMBLE, CONTROL = ARMS = ("aligned", "reverse", "signs", "random")
RIDGE = 0.1
LIMIT = 0.15
MODE = b.DIRECT


def location(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected comparison")
    return ROOT / (arm + ".bf16")


@cache
def config():
    r.checked()
    b.verified(b.SMALL, MODE)
    return {
        "script": checksum(SCRIPT),
        "calibration": r.config(),
        "ranks": read(r.DONE)["digest"],
        "baseline": read(b.receipt(b.SMALL, MODE))["digest"],
        "site": SITE,
        "ridge": RIDGE,
        "limit": LIMIT,
        "evaluation": [read(b.location(b.SMALL, s, MODE))["digest"] for s in b.FORMS],
    }


def fingerprint(x):
    import torch

    return hashlib.sha256(
        x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def solution(x, g, cov, y):
    """Ridge fit in function space, charging for change on ordinary prompt positions."""
    import torch

    x, g, cov, y = x.double(), g.double(), cov.double(), y.double()
    penalty = cov + torch.eye(cov.shape[0], device=x.device) * cov.diag().mean() * RIDGE
    adjusted = torch.linalg.solve(penalty, x.T).T
    kernel = (g @ g.T) * (x @ adjusted.T)
    regular = kernel.diag().mean() * RIDGE
    if not regular > 0:
        raise ValueError("No teacher variation")
    coeff = torch.linalg.solve(kernel + regular * torch.eye(len(x), device=x.device), y)
    return ((g.T * coeff) @ adjusted).float()


def projection(engine):
    return r.network(engine).layers[SITE].mlp.down_proj


def trace(engine, index):
    import torch

    module = projection(engine)
    cases = r.pairs(r.TUNE)
    rows, derivatives = [], []
    gram = torch.zeros((len(index), len(index)), device="cuda")

    def observe(mod, inputs, output):
        value = inputs[0].detach().index_select(2, index).float()
        live = value[mask.bool()]
        gram.addmm_(live.T, live)
        rows.append(value[:, -1].clone())
        output.register_hook(
            lambda grad: derivatives.append(grad[:, -1].detach().float() * 2)
        )

    handle = module.register_forward_hook(observe)
    try:
        for i in range(0, len(cases), r.BATCH):
            trial = r.batch(engine, cases[i : i + r.BATCH])
            mask = trial[0].attention_mask
            r.evaluate(engine, trial, True).sum().backward()
    finally:
        handle.remove()
    x, g = torch.cat(rows), torch.cat(derivatives)
    if len(x) != len(cases) * 2 or len(g) != len(x):
        raise ValueError("Missing gradients")
    return x, g, gram


def orders():
    import numpy as np
    import torch

    scores = np.fromfile(r.SCORES, dtype="<f4").reshape(2, r.DEPTH, r.WIDTH)
    order = r.ranks(torch.from_numpy(scores))
    return {
        arm: order["random" if arm == CONTROL else "sensitive"][SITE, : r.ACTIVE].cuda()
        for arm in ARMS
    }


def edits(engine, indices):
    import torch

    weight = projection(engine).weight
    x, g, cov = trace(engine, indices[MATCH])
    y = torch.ones(len(x), device=x.device)
    true = solution(x, g, cov, y)
    signs = torch.ones(len(x) // 2)
    signs[
        torch.randperm(len(signs), generator=torch.Generator().manual_seed(51581))[::2]
    ] = -1
    sham = solution(x, g, cov, signs.to(x.device).repeat_interleave(2))
    random = solution(*trace(engine, indices[CONTROL]), y)
    strength = min(
        true.norm().item(),
        *(
            LIMIT * weight.index_select(1, i).float().norm().item()
            for i in indices.values()
        ),
    )
    for arm, delta in zip(ARMS, (true, -true, sham, random), strict=True):
        idx = indices[arm]
        base = weight.index_select(1, idx)
        shifted = (base.float() + delta * (strength / delta.norm())).bfloat16()
        actual = (shifted.float() - base.float()).norm().item()
        if not math.isfinite(actual) or not 0.9 * strength < actual < 1.1 * strength:
            raise ValueError("Edit disappeared or changed scale on rounding")
        dest = location(arm)
        raw = shifted.view(torch.uint8).cpu().numpy().tobytes()
        if dest.exists() and dest.read_bytes() != raw:
            raise ValueError("Refit mismatch")
        if not dest.exists():
            tmp = dest.with_suffix(".partial")
            tmp.write_bytes(raw)
            tmp.replace(dest)
        if checksum(dest) != fingerprint(shifted):
            raise ValueError("Column save failed")


@contextmanager
def apply(weight, index, new):
    import torch

    if (
        index.unique().numel() != len(index)
        or not new.isfinite().all()
        or new.dtype != weight.dtype
    ):
        raise ValueError("Invalid replacement")
    before = fingerprint(weight)
    saved = weight.index_select(1, index).detach().clone()
    try:
        with torch.no_grad():
            weight.index_copy_(1, index, new)
        if not torch.equal(weight.index_select(1, index), new):
            raise ValueError("Installation changed values")
        yield (new.float() - saved.float()).norm().item()
    finally:
        with torch.no_grad():
            weight.index_copy_(1, index, saved)
        if fingerprint(weight) != before:
            raise ValueError("Rollback failed")


@cache
def stage(arm, form):
    m = isolated(b.ref)
    m.ROOT = ROOT / arm / form
    m.panel = b.stage(b.SMALL, form).panel
    m.config = lambda mode: {
        **config(),
        "arm": arm,
        "form": form,
        "mode": mode,
        "columns": checksum(location(arm)),
    }
    return m


def margins(engine):
    import torch

    with torch.inference_mode():
        result = {}
        for panel in (r.VERIFY, r.REPEAT):
            pairs = r.pairs(panel)
            result[panel] = (
                torch.cat(
                    [
                        r.evaluate(engine, r.batch(engine, pairs[j : j + r.BATCH]))
                        for j in range(0, len(pairs), r.BATCH)
                    ]
                )
                .cpu()
                .tolist()
            )
        return result


def checked(file=None):
    doc = b.ref.STORE.load(file or DONE, config())
    baseline = r.checked()
    if set(doc) != set(ARMS):
        raise ValueError("Incomplete interventions")
    for arm in ARMS:
        entry = doc[arm]
        if (
            location(arm).stat().st_size != 3072 * r.ACTIVE * 2
            or not 0 < entry["norm"] < 10000
        ):
            raise ValueError("Invalid edit")
        for panel in (r.VERIFY, r.REPEAT):
            v = entry[panel]
            if len(v) != len(baseline[panel]["base"]) or not all(map(math.isfinite, v)):
                raise ValueError("Missing margins")
        for s in b.FORMS:
            stage(arm, s).checked(MODE)
        if entry["responses"] != [
            read(stage(arm, s).marker(MODE))["digest"] for s in b.FORMS
        ]:
            raise ValueError("Different deployment")
    return doc


def run():
    import torch

    from rule_cross import signature

    if DONE.is_file():
        checked()
        return
    torch.set_num_threads(3)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    if signature(b.SMALL) != b.SOURCES[b.SMALL]:
        raise ValueError("Changed parent")
    engine = b.infer.Student(direct=True)
    engine.model.requires_grad_(False)
    ref = {s: r.checked()[s]["base"] for s in (r.VERIFY, r.REPEAT)}
    if margins(engine) != ref:
        raise ValueError("Different initial measurements")
    indices = orders()
    edits(engine, indices)
    weight = projection(engine).weight
    data = {}
    wrapper = b.Engine(engine)
    for arm in ARMS:
        delta = (
            torch.frombuffer(
                bytearray(location(arm).read_bytes()), dtype=torch.bfloat16
            )
            .view(3072, r.ACTIVE)
            .cuda()
        )
        with apply(weight, indices[arm], delta) as size:
            data[arm] = {**margins(engine), "norm": size}
            for form in b.FORMS:
                m = stage(arm, form)
                m.ROOT.mkdir(exist_ok=True, parents=True)
                m.run(MODE, wrapper)
                m.checked(MODE)
            data[arm]["responses"] = [
                read(stage(arm, s).marker(MODE))["digest"] for s in b.FORMS
            ]
        if margins(engine) != ref:
            raise ValueError("Behavior did not return")
        print("Checked independent weight trial and restored", arm, flush=True)
    b.ref.STORE.save(DONE, cfg, data, checked)


def job():
    from campaign import Work

    return Work(
        "reasoning-single-site",
        DONE,
        ("./torch-run", SCRIPT.name),
        (r.DONE, b.receipt(b.SMALL, MODE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:]:
            raise ValueError("Unexpected arguments")
        run()
