"""Distill the intact student's work and the residual that carries it across a cut."""

import re
from contextlib import nullcontext

import rule_recover_residual as residual
from skills_probe import digest
from width_study import read

native, fit, m = residual.native, residual.fit, residual.m
WEIGHT = 0.10
BOTH = tuple(native.SKILLS)
SKILLS = {
    "self-short": (),
    "self-chain": (),
    "self-math": ("arithmetic",),
    "self-both": BOTH,
    "self-best": BOTH,
    "self-other": BOTH,
}


def expand(target):
    """Expand only the multi-subtraction expression. Never change the scored reply."""
    end, answer = fit.lessons.work.split(target)
    source = "".join(chr(v - 1000) for v in target[: end - 1])
    fields = re.fullmatch(
        r"(\d+)\*(\d+)=(\d+)\. (\d+)((?:-\d+)+)=(\d+)\. (\d+)-(\d+)", source
    )
    if not fields or any(str(int(v)) != v for v in re.findall(r"\d+", source)):
        raise ValueError("Unexpected arithmetic work")
    a, b, product, start, costs, last, prev, final = fields.groups()
    value = int(product)
    if value != int(a) * int(b) or product != start:
        raise ValueError("Wrong product")
    work = f"{a}*{b}={product}. "
    for x in costs.split("-")[1:]:
        result = value - int(x)
        work += f"{value}-{x}={result}. "
        value = result
    if (
        str(value) != last
        or last != prev
        or answer != native.steps.tokens(f" {value - int(final)}") + [2]
    ):
        raise ValueError("Wrong balance")
    return native.steps.tokens(work + prev + "-" + final) + [35] + answer


def spec():
    (phase, site), _ = residual.checked()
    return {
        "native": digest(read(native.DONE)),
        "intervention": digest(read(residual.DONE)),
        "site": site,
        "best": phase,
        "weight": WEIGHT,
        "skills": {key: list(v) for key, v in SKILLS.items()},
    }


def training_groups(rows):
    if len(rows) != 12:
        raise ValueError("Changed curriculum")
    return rows[:4] + rows[8:], rows[4:6], rows[6:8]


def normalized_error(state, target):
    import torch.nn.functional as F

    if state.shape != target.shape or state.ndim != 2:
        raise ValueError("Invalid residual shape")
    a, b = (F.normalize(v.float(), dim=-1) for v in (state, target))
    return (a - b).square().sum(dim=-1).mean()


def targets(engine, keep, site, steps, active):
    """Precompute the stationary targets and each segment's initial error."""
    import torch

    key = keep.index(site)
    layers = list(m.base.core.layers_of(engine))
    body = m.base.core.backbone_of(engine)
    refs = {}
    with torch.no_grad():
        for i in active:
            group = training_groups(steps[i][1])[1]
            inputs = m.nt.transfer.batch(group, engine.tok.pad_token_id, "cuda")[0]
            a, b = {}, {}
            with residual.capture(layers, [site], a):
                body(input_ids=inputs, use_cache=False)
            with m.reduced(engine, keep), residual.capture(layers, [site], b):
                body(input_ids=inputs, use_cache=False)
            refs[i] = {}
            for phase in residual.PHASES:
                ix, _ = residual.indices(group, phase, inputs.device)
                state = a[site][ix].contiguous()
                cost = normalized_error(b[site][ix], state)
                if not (cost > 1e-8 and torch.isfinite(cost)):
                    raise ValueError("Empty segment")
                refs[i][phase] = (key, ix, state, cost)
            if len(refs) % 10 == 0:
                print("Prepared", len(refs), "arithmetic pairs", flush=True)
    return refs


class Study:
    def __init__(self, engine, keep, original):
        controls = spec()
        self.best = controls["best"]
        self.kept = native.checked()
        self.original = original
        self.refs = targets(
            engine,
            keep,
            controls["site"],
            self.schedule("self-both"),
            self.kept["arithmetic"],
        )

    def schedule(self, method):
        data = native.replace(self.original, self.kept, SKILLS[method])
        if method == "self-chain":
            for _, group in data:
                group[4:6] = [[p, expand(t)] for p, t in group[4:6]]
        return data

    def update(self, engine, method, index, step):
        group = step[0]
        loss = fit.group_loss(engine, group, False)
        (loss / 2).backward()
        tools = float(loss.detach())
        reasoning = 0.0
        which = None
        if method in ("self-best", "self-other") and index in self.refs:
            phase = (
                self.best
                if method == "self-best"
                else next(p for p in residual.PHASES if p != self.best)
            )
            which = self.refs[index][phase]
        for j, part in enumerate(training_groups(step[1])):
            ctx = nullcontext()
            captured = {}
            apply = which is not None and j == 1
            if apply:
                key, ix, state, start = which
                ctx = residual.capture(m.base.core.layers_of(engine), [key], captured)
            with ctx:
                cost = fit.group_loss(engine, part, True) * (len(part) / len(step[1]))
            reasoning += float(cost.detach())
            objective = cost / 2
            if apply:
                error = normalized_error(captured[key][ix], state) / start
                if not error.requires_grad:
                    raise ValueError("No path to adapter")
                objective = objective + WEIGHT * error
            objective.backward()
        return [tools, reasoning]
