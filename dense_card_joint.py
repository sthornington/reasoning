"""Nonadditivity and physical transfer of the paired layer repairs."""

import sys
from pathlib import Path

import dense_card_union as u
from binding_portable import checksum
from width_study import read

d, m = u.d, u.m
TEST = u.ROOT / "joint.json"
ORDER = (u.C, *u.ARMS)


def layout(base, selections):
    ref = m.mask(base)
    masks = {u.C: ref}
    changes = {}
    for name in u.ARMS:
        keep = selections[name]
        u.shape(keep)
        pair = sorted(set(keep) - set(base))
        if len(pair) != 2 or not set(base).issubset(keep):
            raise ValueError("Changed original layers")
        a, b = pair
        changes[name] = pair
        masks[name] = ref ^ (1 << a) ^ (1 << b)
    singles = sorted({j for pair in changes.values() for j in pair})
    sweep = [
        0,
        ref,
        *[ref ^ (1 << j) for j in singles],
        *dict.fromkeys(masks[name] for name in u.ARMS),
        ref,
        0,
    ]
    return masks, changes, sweep


def config():
    return {
        **m.config(),
        "driver": checksum(Path(__file__)),
        "writer": checksum(Path(u.__file__)),
        "deployments": read(u.DONE)["digest"],
        "comparison": read(d.CHECK)["digest"],
    }


def validate(doc, inputs, base, selections, prior):
    masks, pairs, sweep = layout(base, selections)
    if (
        len(inputs) != 2 * d.N
        or len(prior) != 2
        or any(set(p) != set(d.sweep(base)) for p in prior)
    ):
        raise ValueError("Incomplete prior measurements")
    if (
        set(doc) != {"gated", "physical"}
        or set(doc["physical"]) != set(ORDER)
        or set(doc["gated"]) != {str(k) for k in sweep}
    ):
        raise ValueError("Incomplete joint repair")
    for block in doc.values():
        for values in block.values():
            m.validate(values, len(inputs))
    gated = {int(k): v for k, v in doc["gated"].items()}
    for i, records in enumerate(prior):
        for key, rows in records.items():
            if key in gated and gated[key][i * d.N : (i + 1) * d.N] != rows:
                raise ValueError("Individual probe drift")
    return pairs, {arm: gated[key] for arm, key in masks.items()}, doc["physical"]


def checked(path=TEST):
    inputs = d.inputs()
    base = d.base_layers()
    choices = u.plans()
    docs = []
    for check in (False, True):
        path0 = d.CHECK if check else d.FIT
        data = u.c.load(path0, d.spec(check))
        if set(data["raw"]) != {str(k) for k in d.sweep(base)}:
            raise ValueError("Missing prior probe")
        docs.append({int(k): v for k, v in data["raw"].items()})
    return validate(u.c.load(path, config()), inputs, base, choices, docs)


def run():
    if TEST.exists():
        return checked()
    cfg = config()
    d.checked(True)
    inputs = d.inputs()
    masks, _, sweep = layout(d.base_layers(), u.plans())
    gated = m.measure(u.s.verify(u.s.WIDE), inputs, sweep, "joint-probe", True)
    u.s.verify(u.s.WIDE)
    physical = {}
    for name in (*ORDER, u.C):
        u.verify(name)
        rows = m.measure(u.paths(name), inputs, [0, 0], "joint-" + name, False)[0]
        if physical.setdefault(name, rows) != rows:
            raise ValueError("Changed physical reference")
        u.verify(name)
        print(
            "Checked",
            name,
            "disagreements",
            sum(a[0] != b[0] for a, b in zip(gated[masks[name]], rows, strict=True)),
            flush=True,
        )
    u.c.save(
        TEST,
        cfg,
        {"gated": {str(k): v for k, v in gated.items()}, "physical": physical},
        checked,
    )


def job():
    from campaign import Work

    cmd = (*m.rank.g.c.d.job().command[:-2], "dense_card_joint.py")
    return Work("card-joint-check", TEST, cmd, (d.CHECK, u.DONE))


if __name__ == "__main__":
    from route_revision import report_identifiers

    if len(sys.argv) != 1:
        raise ValueError("Unexpected arguments")
    with report_identifiers():
        run()
