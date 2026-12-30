"""Separate motion along the desired residual correction from orthogonal changes."""

import math
from statistics import mean

import dense_output_path as p
import dense_path_metrics as m
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read


def components(parent, base, candidate):
    import numpy as np

    if not parent.shape == base.shape == candidate.shape:
        raise ValueError("Unpaired state")
    goal = parent - base
    applied = candidate - base
    size = m.power(goal)
    if not size > 0:
        raise ValueError("No reference error")
    along = float(np.sum(goal * applied)) / size
    other = m.power(applied - along * goal) / size
    remaining = m.power(parent - candidate) / size
    check([along, other, remaining])
    return [along, other, remaining]


def check(values):
    along, other, remaining = values
    if not (
        math.isfinite(along)
        and 0 <= other < math.inf
        and 0 <= remaining < math.inf
        and math.isclose(
            remaining, (1 - along) ** 2 + other, abs_tol=1e-10, rel_tol=1e-8
        )
    ):
        raise ValueError("Unbalanced correction")


def measure(parent, base, candidate):
    output = {name: [] for name in m.GPU_KINDS}
    for j in [*range(1, 52, 2), 52]:
        inputs = [
            m.groups(z[:, j * m.DIM : (j + 1) * m.DIM].astype("d"), True)
            for z in (parent, base, candidate)
        ]
        for name, a, b, c in zip(m.GPU_KINDS, *inputs, strict=True):
            output[name].append(components(a, b, c))
    return output


def config(verify):
    return {
        "version": 1,
        "sources": {
            k: (p.checked(k) if verify else read(p.marker(k)))["sha256"]
            for k in p.ORDER
        },
    }


def checked(file=p.DONE):
    doc = read(file)
    data = doc["data"]
    if (
        doc["config"] != config(False)
        or digest(data) != doc["digest"]
        or set(data) != set(p.f.ARMS)
    ):
        raise ValueError("Incomplete correction summary")
    for groups in data.values():
        if set(groups) != set(m.GPU_KINDS):
            raise ValueError("Missing task")
        for states in groups.values():
            if len(states) != 27:
                raise ValueError("Missing layer or final state")
            for values in states:
                check(values)
    return data


def run():
    import numpy as np

    if p.DONE.exists():
        checked()
        return
    cfg = config(True)

    def states(k):
        return np.memmap(
            p.binary(k), mode="r", dtype="<f4", shape=(256, p.trace.STRIDE // 4)
        )

    a, b = states(p.PARENT), states(p.ZERO)
    data = {k: measure(a, b, states(k)) for k in p.f.ARMS}
    if config(True) != cfg:
        raise ValueError("State changed")
    tmp = p.DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(p.DONE)
    print("Checked all correction directions", flush=True)


def report():
    if not p.DONE.is_file():
        return []
    data = checked()
    lines = [
        "### Did the deployed corrections go too far?",
        "",
        "Here every earlier layer runs with its actual correction. The parent and uniform reference carry the same zero-padded tool adapter. Each edited file carries the tool weights and its own down corrections. The inputs are 256 held token histories, including 64 tool histories. Reopening the uniform reference reproduced every captured state. The isolated estimates above used the bare model, so this check also changes the presence of the tool adapter.",
        "",
        "The desired movement points from the uniform state to the parent state. Along is the actual displacement projected onto that direction, in units of its length. A value of one reaches the target along that axis and above one passes it. Other is squared displacement perpendicular to that axis, divided by the original squared error. Remaining equals Other plus the square of one minus Along. Remaining below one means closer to the parent. Counts cover 26 layer outputs. Final columns use the last normalized state.",
        "",
        "| File | Group | Closer /26 | Past target /26 | Mean remaining | Final along | Final other | Final remaining |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in p.f.ARMS:
        for name in m.GPU_KINDS:
            *layers, final = data[k][name]
            lines.append(
                row(
                    k,
                    name,
                    sum(z[2] < 1 for z in layers),
                    sum(z[0] > 1 for z in layers),
                    f"{mean(z[2] for z in layers):.5f}",
                    *(f"{v:.5f}" for v in final),
                )
            )
    return [*lines, ""]
