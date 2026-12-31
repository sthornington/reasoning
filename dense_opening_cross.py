"""Interchange the last adapter's scalar activation between two frozen students."""

import math
from pathlib import Path
from statistics import fmean

import dense_opening_scope as scope
from binding_portable import checksum
from followups import row
from width_study import read

u, m = scope.u, scope.m
f, q, w, c = m.f, m.q, m.w, m.t.c
DONE = u.ROOT / "cross.json"
ARMS = (scope.ROTATED, scope.COPIED)
OWN, OTHER, ZERO, MEAN, SHIFT = MODES = ("own", "other", "zero", "mean", "shift")
TITLE = "### What determines which prompts trigger the new opening?"


def spec():
    return {
        "protocol": scope.setup(),
        "native": read(scope.DONE)["digest"],
        "program": checksum(Path(__file__)),
        "files": [checksum(m.path(m.DROP)), checksum(u.adapter(m.DROP))],
    }


def substitute(hidden, pos, value):
    if hidden.shape[-1] != 4 or value.shape != hidden[pos[0], pos[1], -1].shape:
        raise ValueError("Wrong final direction")
    out = hidden.clone()
    out[pos[0], pos[1], -1] = value.to(hidden)
    return out


def measure(engine, params, batches, token, values=None):
    import torch
    from torch.nn import functional

    a, b = params[-1]
    bank = []
    choices = []
    margins = []

    def hook(module, args, out):
        x = args[0]
        activation = functional.linear(x, a.to(x))
        rows, cols = tuple(batch[1][:2])
        bank.append(activation[rows, cols, -1].clone())
        if values is not None:
            activation = substitute(
                activation,
                (rows, cols),
                values[len(choices) : len(choices) + len(rows)],
            )
        return out + 2 * functional.linear(activation, b.to(x))

    down = q.core.layers_of(engine)[25].mlp.down_proj
    with (
        q.fit.attach(engine, f.SITES[:-1], params[:-1]),
        down.register_forward_hook(hook),
    ):
        for batch in batches:
            scores = q.forward(engine, batch)
            best = scores.argmax(dim=1)
            choices.extend(
                [k, v]
                for k, v in zip(
                    best.tolist(), w.odds(scores, token).tolist(), strict=True
                )
            )
            own = scores[:, token].clone()
            scores[:, token] = -torch.inf
            margins.extend((own - scores.max(dim=1).values).tolist())
    if len(choices) != 224 or values is not None and len(values) != 224:
        raise ValueError("Incomplete intervention")
    return torch.cat(bank), choices, margins


def groups(qs):
    result = {}
    for i, q in enumerate(qs):
        result.setdefault(q.domain, []).append(i)
    if len(result) != 7 or any(len(z) != 32 for z in result.values()):
        raise ValueError("Unmatched tasks")
    return result


def shift(parts):
    domains = list(parts.values())
    ids = [-1] * 224
    for xs, ys in zip(domains, domains[1:] + domains[:1], strict=True):
        for x, y in zip(xs, ys, strict=True):
            ids[x] = y
    if sorted(ids) != list(range(224)) or any(i == j for i, j in enumerate(ids)):
        raise ValueError("Invalid permutation")
    return ids


def checked(file=DONE):
    data = c.load(file, spec())
    native = scope.checked()
    if set(data) != set(ARMS):
        raise ValueError("Missing recipient")
    for arm, part in data.items():
        if set(part) != set(native):
            raise ValueError("Missing skill")
        for table in part.values():
            if set(table) != set(MODES):
                raise ValueError("Missing intervention")
            for counts in table.values():
                hits, changed, activation, margin = counts
                if not (
                    type(hits) is int
                    and type(changed) is int
                    and 0 <= hits <= 32
                    and 0 <= changed <= 32
                    and math.isfinite(margin)
                    and math.isfinite(activation)
                    and abs(hits - table[OWN][0]) <= changed
                ):
                    raise ValueError("Inconsistent count")
            if table[OWN][1] or table[ZERO][2] != 0:
                raise ValueError("Bad reference")
    for skill in native:
        for arm, other in (ARMS, ARMS[::-1]):
            if data[arm][skill][OTHER][2] != data[other][skill][OWN][2]:
                raise ValueError("Changed donor")
    return data


def run():
    import torch

    if DONE.exists():
        return checked()
    cfg = spec()
    scope.checked()
    qs, ids = scope.examples()
    parts = groups(qs)
    token = w.m.checked()["tokens"][1]
    gg, engine, _ = m.z.load()
    before = q.m.base.fingerprint(engine.model)
    params = {k: w.load(gg, scope.files()[k]) for k in ARMS}
    baseline = {
        k: w.load(gg, path)
        for k, path in zip(ARMS, (m.path(m.DROP), u.adapter(m.DROP)), strict=True)
    }
    (x, y), (a, b) = [params[k][-1] for k in ARMS]
    if f.SITES[-1] != 25 or not (
        torch.equal(x[-1], a[-1]) and torch.equal(y[:, -1], b[:, -1])
    ):
        raise ValueError("Different transplanted vectors")
    batches = f.batches(engine, ids)
    data = {}
    with torch.no_grad():
        refs = {k: measure(engine, params[k], batches, token) for k in ARMS}
        for k, other in (ARMS, ARMS[::-1]):
            own, original, _ = refs[k]
            f.replay(original, w.predict(engine, params[k], batches, token))
            values = {
                OWN: own,
                OTHER: refs[other][0],
                ZERO: torch.zeros_like(own),
                MEAN: torch.full_like(own, float(own.float().mean())),
                SHIFT: own[shift(parts)],
            }
            data[k] = {task: {} for task in parts}
            for name, signal in values.items():
                incoming, picks, margins = (
                    refs[k]
                    if name == OWN
                    else measure(engine, params[k], batches, token, signal)
                )
                if not torch.equal(incoming, own):
                    raise ValueError("Changed pre-intervention state")
                if name == ZERO:
                    f.replay(picks, w.predict(engine, baseline[k], batches, token))
                scalars = signal.tolist()
                for task, indices in parts.items():
                    data[k][task][name] = [
                        sum(picks[i][0] == token for i in indices),
                        sum(picks[i][0] != original[i][0] for i in indices),
                        fmean(scalars[i] for i in indices),
                        fmean(margins[i] for i in indices),
                    ]
                print("Verified", k, name, flush=True)
            f.replay(original, w.predict(engine, params[k], batches, token))
    if q.m.base.fingerprint(engine.model) != before:
        raise ValueError("Changed model")
    c.save(DONE, cfg, data, checked)


def report():
    if not DONE.exists():
        return []
    data = checked()
    native = scope.checked()
    return [
        TITLE,
        "",
        "The [interchange test](ACTIVATIONS.md#does-selectivity-come-from-the-signal-or-the-receiving-model) replaces only the activation of the final copied row. Other uses the corresponding activation in the other student. Mean uses one scalar for every question in that model. Shift takes the activation from a different task. Changed counts any next choice that differs from the same reconstructed model with its own activation. Margin is the target logit minus the strongest competing logit.",
        "",
        "| Recipient | Task | Activation | Native target /32 | Target /32 | Changed /32 | Mean scalar | Mean margin |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *[
            row(
                arm,
                task,
                method,
                native[task][arm][1],
                hits,
                changes,
                f"{scalar:.5f}",
                f"{margin:+.3f}",
            )
            for arm, part in data.items()
            for task, table in part.items()
            for method, (hits, changes, scalar, margin) in table.items()
        ],
        "",
    ]


def job():
    from campaign import Work

    return Work(
        "opening-cross",
        DONE,
        ("./torch-run", "dense_opening_cross.py"),
        (scope.DONE, u.FIRST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
