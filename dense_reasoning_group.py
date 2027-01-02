"""Sort input channels before quantizing down weights, then undo the sort on load."""

import sys
from functools import cache
from pathlib import Path

import dense_reasoning_output_eval as test
import dense_reasoning_precision as z
import dense_reasoning_projections as p
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
b, r, c = z.b, z.r, z.codec
MODE = b.DIRECT
ROOT = r.ROOT / "grouping"
MAGIC = b"INPUTS004"
PLAIN, RMS, RANDOM, ACTIVE, EFFECT = ARMS = (
    "natural",
    "magnitude",
    "random",
    "energy",
    "sensitive",
)


def orders(body, scores, arm):
    import torch

    if arm == PLAIN:
        return torch.arange(r.WIDTH).expand(len(body.layers), -1)
    if arm == RMS:
        return torch.stack(
            [
                layer.mlp.down_proj.weight.detach()
                .float()
                .square()
                .mean(0)
                .cpu()
                .argsort(descending=True, stable=True)
                for layer in body.layers
            ]
        )
    if arm not in ARMS:
        raise ValueError("Unknown grouping")
    return r.ranks(scores)[arm]


def down_matrix(stream, w, ids=None):
    import torch

    save = ids is not None
    n = w.shape[1]
    if n >= 32768 or n % c.WIDTH:
        raise ValueError("Invalid input channel count")
    if not save:
        ids = c.unpack(stream, n, torch.int16, w.device).long()
    ids = ids.to(w.device)
    if ids.dtype != torch.long or not torch.equal(
        ids.sort().values, torch.arange(n, device=w.device)
    ):
        raise ValueError("Invalid down channel order")
    if save:
        stream.write(c.raw(ids.short()))
        ordered = w.index_select(1, ids)
    else:
        ordered = torch.empty_like(w)
    c.matrix(stream, ordered, 4, save)
    if not save:
        w.index_copy_(1, ids, ordered)


def transform(body, stream, order=None, bits=None):
    import torch

    save = order is not None
    if save:
        if bits != c.FLAT or len(order) != len(body.layers):
            raise ValueError("Invalid grouping plan")
        stream.write(MAGIC)
    elif stream.read(len(MAGIC)) != MAGIC:
        raise ValueError("Unexpected grouping format")
    n = 0
    for weight, precision in c.tensors(body):
        n += weight.numel()
        if precision != 16:
            c.matrix(stream, weight, precision, save)
        elif save:
            stream.write(c.raw(weight))
        else:
            weight.copy_(
                c.unpack(stream, weight.numel(), torch.bfloat16, weight.device)
            )
    for i, layer in enumerate(body.layers):
        gate, up, down = c.ordered(layer.mlp)
        if gate.shape != up.shape or gate.shape != down.shape:
            raise ValueError("Unequal projections")
        n += 3 * gate.numel()
        c.matrix(stream, gate, 4, save)
        c.matrix(stream, up, 4, save)
        down_matrix(stream, down.T, order[i] if save else None)
    if n != sum(w.numel() for w in body.parameters()) or (not save and stream.read(1)):
        raise ValueError("Incomplete or oversized grouped file")
    return n


@cache
def codec():
    private = isolated(c)
    private.transform = transform
    return private


def build(path, arm):
    import numpy as np
    import torch

    from rule_cross import signature

    if signature(b.SMALL) != b.SOURCES[b.SMALL]:
        raise ValueError("Unexpected source model")
    r.checked()
    engine = b.infer.Student(direct=True)
    scores = torch.from_numpy(
        np.fromfile(r.SCORES, dtype="<f4").reshape(2, r.DEPTH, r.WIDTH)
    )
    layout = orders(r.network(engine), scores, arm)
    if (
        codec().write(path, engine, layout, c.FLAT) != z.TEXT
        or (path / "text.bin").stat().st_size != z.BYTES
    ):
        raise ValueError("Unexpected grouped file size")
    return z.token_fingerprint(engine.tok)


@cache
def study(panel):
    if panel not in test.PANELS:
        raise ValueError("Unknown problem set")
    unit = isolated(z)
    unit.ROOT, unit.ARMS, unit.codec, unit.build = ROOT / panel, ARMS, codec(), build
    base, stage, validate = unit.config, unit.stage, unit.validated

    @cache
    def config(arm, mode):
        if arm not in ARMS or mode != MODE:
            raise ValueError("Unknown grouping condition")
        sample = test.cohort(panel)
        previous = None
        if panel == test.OTHER:
            parent = study(test.INITIAL)
            parent.validated(arm, mode)
            previous = read(parent.marker(arm, mode))["digest"]
        return {
            **base(arm, mode),
            "bits": list(c.FLAT),
            "axis": "input",
            "panel": panel,
            "examples": [b.digest(sample.panel(s)) for s in b.FORMS],
            "driver_update": checksum(SCRIPT),
            "screen": read(p.DONE)["digest"],
            "earlier": previous,
        }

    @cache
    def trial(arm, form):
        item = stage(arm, form)
        item.panel = test.cohort(panel).reference(form).panel
        return item

    def checked(arm, mode, file=None):
        result = validate(arm, mode, file)
        if panel == test.OTHER:
            first = study(test.INITIAL).validated(arm, mode)
            if any(
                result[k] != first[k]
                for k in ("model", "weights", "parameters", "package")
            ):
                raise ValueError("Different model on repeat")
        return result

    unit.config, unit.stage, unit.validated = config, trial, checked
    return unit


def jobs():
    from campaign import Work

    for panel in test.PANELS:
        for arm in ARMS:
            deps = (p.DONE, z.marker(z.UNIFORM, MODE))
            if panel == test.OTHER:
                deps += (test.repeat.DONE, study(test.INITIAL).marker(arm, MODE))
            yield Work(
                f"reasoning-group-{panel}-{arm}",
                study(panel).marker(arm, MODE),
                ("./torch-run", SCRIPT.name, panel, arm),
                deps,
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        _, sample, arm = sys.argv
        print("Verified grouping", sample, arm, study(sample).run(arm, MODE)["weights"])
