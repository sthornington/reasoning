"""Cross the token table, attention and gated MLP precision in one fixed parent."""

import sys
from functools import cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_reasoning_precision as z
import dense_reasoning_write as edit
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
b, r = z.b, z.r
MODE = b.DIRECT
FORM = b.FORMS[0]
ROOT = r.ROOT / "components"
DONE = ROOT / "verified.json"
BASE, UNIFORM, RANKED = "original", z.UNIFORM, z.SENSITIVE
MLP = (BASE, UNIFORM, RANKED)
SOURCES = tuple(product((0, 1), (0, 1), MLP))


def label(values):
    if values not in SOURCES:
        raise ValueError("Unexpected precision")
    e, a, m = values
    return f"e{e}-a{a}-{m}"


def bucket(name):
    if name == "embed_tokens.weight":
        return 0
    if ".self_attn." in name:
        return 1
    if ".mlp." in name:
        return 2
    if name.endswith("norm.weight"):
        return 3
    raise ValueError("Unexpected text parameter")


def donor(name, values):
    e, a, m = values
    return (UNIFORM if e else BASE, UNIFORM if a else BASE, m, BASE)[bucket(name)]


def reference(arm):
    if arm == BASE:
        return b.checked(b.SMALL, FORM, MODE)
    return z.stage(arm, FORM).checked(MODE)


@cache
def config():
    r.checked()
    return {
        "scripts": [
            checksum(p)
            for p in (
                SCRIPT,
                b.SCRIPT,
                r.SCRIPT,
                edit.SCRIPT,
                z.SCRIPT,
                Path(z.codec.__file__),
            )
        ],
        "original": read(b.location(b.SMALL, FORM, MODE))["digest"],
        "models": [z.validated(arm, MODE)["model"] for arm in (UNIFORM, RANKED)],
        "markers": [read(z.marker(arm, MODE))["digest"] for arm in (UNIFORM, RANKED)],
        "form": FORM,
        "layout": [label(k) for k in SOURCES],
    }


@cache
def trial(values):
    unit = isolated(b.ref)
    unit.ROOT = ROOT / label(values)
    unit.panel = b.stage(b.SMALL, FORM).panel
    unit.config = lambda mode: {**config(), "item": label(values), "mode": mode}
    return unit


def paired(values):
    return trial(values).checked(MODE)


def verify_endpoint(values):
    e, a, m = values
    if values == (0, 0, BASE) or (e and a and m != BASE):
        actual = paired(values)
        if actual[:3] != reference(m)[:3]:
            raise ValueError(
                "Hybrid disagrees with independent original or packed endpoint"
            )


def checked(file=None):
    import math

    data = b.ref.STORE.load(file or DONE, config())
    if set(data) != {label(s) for s in SOURCES}:
        raise ValueError("Missing factorial cells")
    base = r.checked()
    for s in SOURCES:
        item = data[label(s)]
        paired(s)
        verify_endpoint(s)
        if (
            set(item) != {"outputs", r.VERIFY, r.REPEAT}
            or item["outputs"] != read(trial(s).marker(MODE))["digest"]
        ):
            raise ValueError("Mismatched hybrid results")
        for panel in (r.VERIFY, r.REPEAT):
            current = item[panel]
            target = base[panel]["base"]
            if (
                len(current) != len(target)
                or not all(map(math.isfinite, current))
                or (s == (0, 0, BASE) and current != target)
            ):
                raise ValueError("Invalid diagnostic")
    return data


def load(arm):
    # Rebuild the measured on-disk endpoint, then discard its scratch directory.
    with TemporaryDirectory(dir="/dev/shm") as folder:
        path = Path(folder)
        tokens = z.build(path, arm)
        engine, meta = z.reload(path, tokens)
    if meta["model"] != z.validated(arm, MODE)["model"]:
        raise ValueError("Different weight file")
    return engine.model.model.model


def banks(engine):
    import torch

    body = r.network(engine)
    if body.embed_tokens.weight is not engine.model.lm_head.weight:
        raise ValueError("Missing tied output")
    groups = {BASE: {name: w.detach().clone() for name, w in body.named_parameters()}}
    for arm in (UNIFORM, RANKED):
        group = dict(load(arm).named_parameters())
        if groups[BASE].keys() != group.keys():
            raise ValueError("Unmatched model keys")
        for name, x in group.items():
            if bucket(name) == 3 and not torch.equal(x, groups[BASE][name]):
                raise ValueError("Changed normalization")
            if (
                arm == RANKED
                and bucket(name) != 2
                and not torch.equal(x, groups[UNIFORM][name])
            ):
                raise ValueError("Different non-MLP weights")
        groups[arm] = group
    return groups


def install(body, snapshots, values):
    import torch

    with torch.no_grad():
        for name, param in body.named_parameters():
            proposed = snapshots[donor(name, values)][name]
            param.copy_(proposed)
            if not torch.equal(param, proposed):
                raise ValueError("Failed component copy")


def run():
    import torch

    from rule_cross import signature

    if DONE.exists():
        checked()
        return
    torch.set_num_threads(3)
    cfg = config()
    if signature(b.SMALL) != b.SOURCES[b.SMALL]:
        raise ValueError("Unexpected parent")
    engine = b.infer.Student(direct=True)
    wrapper = b.Engine(engine)
    original = r.network(engine)
    snapshots = banks(engine)
    result = {}
    try:
        for values in SOURCES:
            unit = trial(values)
            unit.ROOT.mkdir(exist_ok=True, parents=True)
            install(original, snapshots, values)
            scores = edit.margins(engine)
            unit.run(MODE, wrapper)
            verify_endpoint(values)
            result[label(values)] = {
                **scores,
                "outputs": read(unit.marker(MODE))["digest"],
            }
            print(
                "Verified hybrid",
                label(values),
                sum(v[1] for v in paired(values)[0].values()),
                flush=True,
            )
    finally:
        install(original, snapshots, (0, 0, BASE))
    if edit.margins(engine) != {
        k: r.checked()[k]["base"] for k in (r.VERIFY, r.REPEAT)
    }:
        raise ValueError("Rollback changed margins")
    prompts = b.q.first(b.test.cohort().panel(FORM))[: b.ref.BATCH]
    if (
        wrapper.generate(prompts, b.ref.limit(MODE))
        != reference(BASE)[1][: len(prompts)]
    ):
        raise ValueError("Rollback changed generations")
    b.ref.STORE.save(DONE, cfg, result, checked)


def job():
    from campaign import Work

    return Work(
        "reasoning-components",
        DONE,
        ("./torch-run", SCRIPT.name),
        tuple(z.marker(k, MODE) for k in (UNIFORM, RANKED)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:]:
            raise ValueError("Unexpected arguments")
        run()
