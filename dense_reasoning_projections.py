"""Independently cross gate, up and down rounding in the original dense student."""

from functools import cache
from itertools import product
from pathlib import Path

import dense_reasoning_components as c
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = c.ROOT / "projections"
DONE = ROOT / "verified.json"
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
# Match the parent driver's restoration tuple (0, 0, BASE).
SOURCES = tuple(product((0, 1), (0, 1), (c.BASE, c.UNIFORM)))


def switches(values):
    if values not in SOURCES:
        raise ValueError("Unexpected projection choices")
    gate, up, down = values
    return gate, up, int(down == c.UNIFORM)


def label(values):
    g, u, d = switches(values)
    return f"gate{g}-up{u}-down{d}"


def donor(name, values):
    if c.bucket(name) != 2:
        return c.BASE
    which = PROJECTIONS.index(name.split(".")[-2])
    return c.UNIFORM if switches(values)[which] else c.BASE


def banks(engine):
    body = c.r.network(engine)
    if body.embed_tokens.weight is not engine.model.lm_head.weight:
        raise ValueError("Missing tied projection")
    base = {name: w.detach().clone() for name, w in body.named_parameters()}
    packed = dict(c.load(c.UNIFORM).named_parameters())
    if base.keys() != packed.keys():
        raise ValueError("Missing source parameter")
    for site, chosen in enumerate(((1, 0, c.BASE), (0, 1, c.BASE), (0, 0, c.UNIFORM))):
        changed = [k for k in base if donor(k, chosen) == c.UNIFORM]
        if len(changed) != c.r.DEPTH or any(
            f".mlp.{PROJECTIONS[site]}.weight" not in k for k in changed
        ):
            raise ValueError("Unexpected projection")
    return {c.BASE: base, c.UNIFORM: packed}


@cache
def config():
    c.checked()
    return {
        "driver": checksum(SCRIPT),
        "prior": read(c.DONE)["digest"],
        "source": c.config(),
        "layout": [label(v) for v in SOURCES],
    }


@cache
def study():
    unit = isolated(c)
    unit.ROOT, unit.DONE = ROOT, DONE
    unit.SOURCES, unit.label, unit.donor = SOURCES, label, donor
    unit.banks, unit.config = banks, config

    def endpoint(values):
        if (
            values in (SOURCES[0], SOURCES[-1])
            and unit.paired(values)[:3] != c.paired((0, 0, values[-1]))[:3]
        ):
            raise ValueError("Different endpoint generations")

    unit.verify_endpoint = endpoint
    validate = unit.checked

    def checked(file=None):
        result = validate(file)
        old = c.checked()
        for s in (SOURCES[0], SOURCES[-1]):
            before = old[c.label((0, 0, s[-1]))]
            if any(
                result[label(s)][key] != before[key] for key in (c.r.VERIFY, c.r.REPEAT)
            ):
                raise ValueError("Different endpoint margins")
        return result

    unit.checked = checked
    return unit


def job():
    from campaign import Work

    return Work("reasoning-projections", DONE, ("./torch-run", SCRIPT.name), (c.DONE,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study().run()
