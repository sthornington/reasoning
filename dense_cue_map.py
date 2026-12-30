"""Locate cue multiplication in the wide student's gated feed-forward layers."""

import math
import random
import re
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import dense_cross_cases as cases
import dense_scale_export as export
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, p, q, c = export.fit, export.p, export.q, export.c
N, H, B = f.N, p.f.FULL, p.f.GROUPS
SEED = 396481
ROOT = f.ROOT / "cue"
DONE = ROOT / "map.json"
MIX, OPPOSITE, CARRIED = SORTS = ("mixed", "opposite", "carried")
WEAK, PERMUTE, KEEP, OTHER = ("weak", "permute", "selected", "other")
PATCHES = (MIX, CARRIED, WEAK, PERMUTE, KEEP, OTHER)
YES, NO = 57445, 14089
BATCH = 16
NAMES = [
    "Amber",
    "Atlas",
    "Aspen",
    "Acorn",
    "Aurora",
    "Arbor",
    "Autumn",
    "Auburn",
    "Alder",
    "Anchor",
    "Barley",
    "Bridge",
    "Bluff",
    "Briar",
    "Canal",
    "Cherry",
    "Cloud",
    "Coral",
    "Cotton",
    "Cove",
    "Delta",
    "Drift",
    "Field",
    "Flint",
    "Forest",
    "Frost",
    "Harbor",
    "Hazel",
    "Holly",
    "Indigo",
    "Larch",
    "Leaf",
    "Linden",
    "Maple",
    "Mint",
    "Opal",
    "Plum",
    "River",
    "Rose",
    "Stone",
]


def panels():
    """Same task templates, disjoint cases even without the case identifiers."""
    used = {x.prompt.split(". ", 1)[1] for s in cases.SPLITS for x in cases.items(s)}
    rename = dict(zip(cases.NAMES, NAMES, strict=True))
    if len(set(NAMES) | set(cases.NAMES)) != len(NAMES) * 2:
        raise ValueError("Overlapping aliases")
    names = re.compile(r"\b(" + "|".join(cases.NAMES) + r")\b")
    rng = random.Random(SEED)
    serials = iter(
        rng.sample(range(1000, 9999), sum(cases.COUNTS.values()) * len(cases.DOMAINS))
    )
    out = {}
    for split in cases.SPLITS:
        out[split] = []
        for _ in range(cases.COUNTS[split]):
            for domain in cases.DOMAINS:
                serial = next(serials)
                for _ in range(500):
                    group = cases.group(domain, split, rng, serial)
                    group = [
                        cases.Item(
                            v.domain, names.sub(lambda m: rename[m[0]], v.prompt), v.yes
                        )
                        for v in group
                    ]
                    texts = {v.prompt.split(". ", 1)[1] for v in group}
                    if len(texts) == 4 and used.isdisjoint(texts):
                        break
                else:
                    raise ValueError("No distinct group")
                used.update(texts)
                out[split].extend(group)
    return out


def config():
    return {
        "code": checksum(Path(__file__)),
        "source": checksum(Path(cases.__file__)),
        "cases": {s: digest(list(map(asdict, rows))) for s, rows in panels().items()},
        "wider": c.setup()["reference"]["model"],
        "cut": read(p.DONE)["digest"],
        "seed": SEED,
        "batch": BATCH,
        "adapter": None,
    }


def parts(x):
    """Quarter sums in the constant, A, B and AB directions."""
    if x.ndim != 2 or len(x) % 4 or not len(x):
        raise ValueError("Need complete groups")
    a, b, c0, d = x.reshape(-1, 4, x.shape[-1]).unbind(1)
    return tuple(
        u / 4 for u in (a + b + c0 + d, a - b + c0 - d, a + b - c0 - d, a - b - c0 + d)
    )


def separate(gate, up):
    """Return signed per-example terms without using any answer labels."""
    import torch

    if gate.shape != up.shape:
        raise ValueError("Unaligned branch")
    g, u = gate.float(), up.float()
    g0, ga, gb, gab = parts(g)
    u0, ua, ub, uab = parts(u)
    mix = ga * ub + gb * ua
    carried = g0 * uab + gab * u0
    cross = parts(g * u)[-1]
    if not torch.allclose(mix + carried, cross, atol=2e-5, rtol=2e-4):
        raise ValueError("Incomplete interaction")

    def spread(z):
        return torch.stack((z, -z, -z, z), dim=1).flatten(0, 1)

    return spread(mix), spread(carried)


def options():
    choices = []
    for layer in p.files()["layers"]:
        a, b = [set(layer["scores"][k]["drop"]) for k in f.CUTS]
        if len(a) != 10 or len(b) != 10 or B - 1 not in a & b:
            raise ValueError("Changed cuts")
        choices.append((sorted(a & b), sorted(a ^ b)))
    if sum(len(v) for _, v in choices) != 98 or len(choices) != N:
        raise ValueError("Changed number of disputed groups")
    return choices


def sort(scores, choices):
    """Preserve half of the disputed groups independently in each layer."""
    if (
        set(scores) != {MIX, CARRIED}
        or len(choices) != N
        or any(
            len(values) != N
            or any(len(v) != B or not all(map(math.isfinite, v)) for v in values)
            for values in scores.values()
        )
    ):
        raise ValueError("Invalid ranking inputs")
    result = {arm: [] for arm in SORTS}
    for i, (shared, disputed) in enumerate(choices):
        if (
            len(shared) + len(disputed) // 2 != 10
            or len(disputed) % 2
            or len(set(shared + disputed)) != len(shared + disputed)
        ):
            raise ValueError("Unmatched disagreement")

        def ordered(values, disputed=disputed):
            return sorted(disputed, key=lambda j: (-values[j], j))

        mix = ordered(scores[MIX][i])
        keep = len(disputed) // 2
        result[MIX].append(mix[:keep])
        result[OPPOSITE].append(mix[keep:])
        result[CARRIED].append(ordered(scores[CARRIED][i])[:keep])
    return result


def choose(scores):
    effects = [sum(v) for v in scores[MIX]]
    best = min(range(N), key=lambda i: (-effects[i], i))
    weak = min((i for i in range(N) if i != best), key=lambda i: (abs(effects[i]), i))
    return {"best": best, "weak": weak, "retain": sort(scores, options())}


def encode(engine, rows):
    data = []
    for x in rows:
        prompt, gold = q.m.nt.transfer.encode(
            engine.tok,
            {
                "system": cases.SYSTEM,
                "user": x.prompt,
                "gold": "YES" if x.yes else "NO",
            },
        )
        if (
            not 4 < len(prompt) <= 512
            or prompt[-4:] != [34, 35, 6566, 1058]
            or gold != [YES if x.yes else NO, 2]
        ):
            raise ValueError("Wrong response encoding")
        data.append((prompt, gold[:1]))
    if len(data) % BATCH or len({tuple(row[0]) for row in data}) != len(data):
        raise ValueError("Incomplete or duplicate input")
    for i in range(0, len(data), BATCH):
        yield q.pack(engine, data[i : i + BATCH])


def margin(logits, labels):
    import torch

    return (logits[:, YES] - logits[:, NO]) * torch.where(labels == YES, 1, -1)


def summary(logits, labels):
    return [
        margin(logits, labels).detach().tolist(),
        logits.detach().argmax(1).tolist(),
    ]


def measure(engine, batch, gradient):
    """Record both branches before multiplication and the actual product."""
    import torch

    ix = tuple(batch[1][:2])
    store = {}
    leaves = {}

    def capture(i, mlp):
        store[i] = {}

        def gate(_m, _args, z):
            store[i]["g"] = mlp.act_fn(z[ix].detach())

        def up(_m, _args, z):
            store[i]["u"] = z[ix].detach()

        def down(_m, args):
            row = store[i]
            row["z"] = args[0][ix].detach()
            if gradient:
                v = torch.zeros_like(row["z"], requires_grad=True)
                leaves[i] = v
                y = args[0].clone()
                y[ix] = args[0][ix] + v
                return (y,)

        return gate, up, down

    with torch.set_grad_enabled(gradient), ExitStack() as hooks:
        for i, layer in enumerate(q.core.layers_of(engine)):
            mlp = layer.mlp
            g, u, z = capture(i, mlp)
            hooks.enter_context(mlp.gate_proj.register_forward_hook(g))
            hooks.enter_context(mlp.up_proj.register_forward_hook(u))
            hooks.enter_context(mlp.down_proj.register_forward_pre_hook(z))
        logits = q.forward(engine, batch)
        if gradient:
            grad = torch.autograd.grad(
                margin(logits, batch[1][2]).sum(), [leaves[i] for i in range(N)]
            )
    if len(store) != N:
        raise ValueError("Missing layer")
    pieces = []
    for i in range(N):
        g, u, z = [store[i][k] for k in ("g", "u", "z")]
        if tuple(z.shape) != (BATCH, H) or not torch.equal(g * u, z):
            raise ValueError("Gate multiplication failed to replay")
        pieces.append(separate(g, u))
    mixed, carried = [torch.stack(x) for x in zip(*pieces, strict=True)]
    if gradient:
        values = torch.stack(grad).float()
        out = {
            k: (part * values).reshape(N, BATCH, B, 256).sum(3).mean(1)
            for k, part in ((MIX, mixed), (CARRIED, carried))
        }
    else:
        out = (mixed, carried)
    return logits.detach(), out


def shifts(pieces, plan, perm):
    """All simultaneous removals use the unaltered pass as the reference."""
    import torch

    mixed, carried = pieces
    i, j = plan["best"], plan["weak"]
    selected = {
        MIX: {i: mixed[i]},
        CARRIED: {i: carried[i]},
        WEAK: {j: mixed[j]},
        PERMUTE: {i: mixed[i][:, perm]},
    }
    for name, arm in ((KEEP, MIX), (OTHER, OPPOSITE)):
        change = {}
        for layer, ids in enumerate(plan["retain"][arm]):
            if ids:
                terms = mixed[layer].reshape(BATCH, B, 256)
                masked = torch.zeros_like(terms)
                masked[:, ids] = terms[:, ids]
                change[layer] = masked.flatten(1)
        selected[name] = change
    return selected


def remove(engine, batch, changes):
    ix = tuple(batch[1][:2])

    def hook_for(term):
        def hook(_m, args):
            x = args[0].clone()
            x[ix] = (x[ix].float() - term).to(x)
            return (x,)

        return hook

    with ExitStack() as hooks:
        for j, term in changes.items():
            down = q.core.layers_of(engine)[j].mlp.down_proj
            hooks.enter_context(down.register_forward_pre_hook(hook_for(term)))
        return q.forward(engine, batch)


def validate_scores(scores, split, arms):
    rows = panels()[split]
    if set(scores) != set(arms):
        raise ValueError("Incomplete interventions")
    for entries in scores.values():
        if len(entries) != len(rows) // BATCH:
            raise ValueError("Wrong number of blocks")
        for margins, ids in entries:
            if (
                len(margins) != BATCH
                or len(ids) != BATCH
                or any(not math.isfinite(z) for z in margins)
                or any(type(x) is not int or not 0 <= x < 131072 for x in ids)
            ):
                raise ValueError("Invalid recorded margins")


def records(file=DONE):
    data = c.load(file, config())
    if data["plan"] != choose(data["estimates"]):
        raise ValueError("Rank order changed")
    validate_scores(data["discovery"], cases.FIT, ["baseline"])
    validate_scores(data["replication"], cases.CHECK, ["baseline", *PATCHES])
    return data


def main():
    import torch

    if DONE.exists():
        return records()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    _, engine = f.d.load_parent()
    fp = q.m.base.fingerprint(engine.model)
    dataset = panels()
    estimates = []
    discovery = {"baseline": []}
    for batch in encode(engine, dataset[cases.FIT]):
        logits, values = measure(engine, batch, True)
        with torch.no_grad():
            if not torch.equal(logits, q.forward(engine, batch)):
                raise ValueError("Gradient pass altered computation")
        estimates.append(values)
        discovery["baseline"].append(summary(logits, batch[1][2]))
    effects = {
        name: torch.stack([v[name] for v in estimates]).double().mean(0).tolist()
        for name in (MIX, CARRIED)
    }
    plan = choose(effects)
    print("Frozen sites", plan["best"], plan["weak"], flush=True)
    perm = torch.randperm(H, generator=torch.Generator().manual_seed(SEED)).cuda()
    scores = {k: [] for k in ("baseline", *PATCHES)}
    with torch.no_grad():
        for batch in encode(engine, dataset[cases.CHECK]):
            labels = batch[1][2]
            logits, pieces = measure(engine, batch, False)
            edits = shifts(pieces, plan, perm)
            zero = {i: torch.zeros_like(term) for i, term in edits[KEEP].items()}
            if not torch.equal(remove(engine, batch, zero), logits):
                raise ValueError("Zero displacement changed computation")
            scores["baseline"].append(summary(logits, labels))
            for arm, terms in edits.items():
                scores[arm].append(summary(remove(engine, batch, terms), labels))
            if not torch.equal(q.forward(engine, batch), logits):
                raise ValueError("Intervention did not roll back")
    if fp != q.m.base.fingerprint(engine.model) or config() != cfg:
        raise ValueError("Source changed")
    data = {
        "plan": plan,
        "estimates": effects,
        "discovery": discovery,
        "replication": scores,
    }
    c.save(DONE, cfg, data, records)
    print("Verified gated interaction probes", flush=True)


def job():
    from campaign import Work

    return Work(
        "cue-product-map",
        DONE,
        ("./torch-run", "dense_cue_map.py"),
        (p.DONE, cases.SEAL),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main()
