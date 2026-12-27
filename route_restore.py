"""Find destructive lookup changes by causal replay, then test complete restored models."""

import argparse
import math
import random
from contextlib import contextmanager
from statistics import mean

import dispatch_study as commands
from core_fit import backbone_of
from depth_fit import FINAL, label, marker, verify
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from relay_study import DIRECT, ROOT, collect, panel, protocol
from route_rollback import MAP, REP
from route_suffix import NEW
from route_transfer import load_checked, projections, replace_outputs, transplant
from skills_probe import LAB, digest
from transfer import batch, encode
from width_study import SEEDS, read

SEED = SEEDS[0]
FIT = "weakpermuted"
LAYERS = tuple(range(4, 10))
COUNT = {"fit": 12, "replicate": 16}
ROUTES = {"fit": MAP, "replicate": REP}
RANDOM = 391786
BASE = ROOT / "restore"
SELECTION = BASE / "selection.json"
SCAN = BASE / "replication.json"
ARMS = {"high": "Highest score", "low": "Lowest score", "random": "Random interior"}
SITES = tuple(f"{kind}{i}" for kind in "qv" for i in LAYERS)


def name(arm):
    if arm not in ARMS:
        raise ValueError("Unknown restoration")
    return f"restore_{SEED}_{arm}"


def candidates(seed):
    return {name(k): "Restore · " + v for k, v in ARMS.items()} if seed == SEED else {}


def metadata():
    refs = {k: verify(SEED, k) for k in ("base", FIT)}
    cfg = refs[FIT]["spec"]
    if (
        any(read(marker(SEED, k)) != v for k, v in refs.items())
        or refs["base"]["model"] != cfg["source"]
        or tuple(range(cfg["start"], cfg["start"] + cfg["span"])) != LAYERS
    ):
        raise ValueError("Unmatched sources")
    return {
        "version": 1,
        "sources": {k: v["model"] for k, v in refs.items()},
        "fit": digest(refs),
        "seed": RANDOM,
        "families": COUNT,
        "commands": {k: commands.protocol(k) for k in (*COUNT, "test")},
        "routes": {k: protocol(k) for k in (MAP, REP, FINAL, NEW)},
    }


def means(values, n):
    if len(values) != n or any(
        len(row) != 4 or not all(math.isfinite(x) for x in row) for row in values
    ):
        raise ValueError("Invalid command or route contrasts")
    return tuple(map(mean, zip(*values, strict=True)))


def selection(discovery):
    if set(discovery) != set(SITES):
        raise ValueError("Incomplete causal map")
    rng = random.Random(RANDOM)
    ranks = {}
    for site in SITES:
        first, second, reading, route = means(discovery[site], COUNT["fit"])
        ranks[site] = (first + second) / 2 + min(0, reading) + min(0, route)
    choices = {k: [] for k in ARMS}
    for kind in "qv":
        ordered = sorted(
            (s for s in SITES if s[0] == kind), key=lambda s: (-ranks[s], int(s[1:]))
        )
        choices["high"].append(ordered[0])
        choices["low"].append(min(ordered[1:], key=lambda s: (ranks[s], int(s[1:]))))
        choices["random"].append(
            rng.choice(
                [
                    s
                    for s in ordered
                    if s not in (choices["high"][-1], choices["low"][-1])
                ]
            )
        )
    return choices


def batches(tok, split, device="cuda"):
    if split not in COUNT:
        raise ValueError("No selection on final cases")
    n = COUNT[split]
    commands_in = [q.training() for q in commands.examples(split)[: 8 * n]]
    routes_in = [
        {"system": DIRECT, "user": q.prompt, "gold": q.gold}
        for q in panel(ROUTES[split])
    ]
    data = []
    for items, width in ((commands_in, 8), (routes_in, 12)):
        if len(items) != n * width:
            raise ValueError("Incomplete families")
        rows = [encode(tok, r) for r in items]
        if any(not x or len(y) < 2 or y[-1] != tok.eos_token_id for x, y in rows):
            raise ValueError("Unterminated label")
        data.append(
            [
                batch(rows[i : i + 2 * width], tok.pad_token_id, device)
                for i in range(0, len(rows), 2 * width)
            ]
        )
    return data


def likelihood(engine, b):
    import torch

    x, (idx, pos, y) = b
    h = backbone_of(engine)(input_ids=x, use_cache=False).last_hidden_state
    logits = engine.model.lm_head(h[idx, pos]).float()
    logp = -torch.nn.functional.cross_entropy(logits, y, reduction="none")
    # Sum before averaging families. Avoid atomic reductions with nondeterministic order.
    t = torch.arange(len(x), device=x.device)
    return (logp[None, :] * (idx[None, :] == t[:, None])).sum(1)


def measure(engine, data):
    import torch

    tool, route = [torch.cat([likelihood(engine, b) for b in group]) for group in data]
    states = tool.view(-1, 2, 4).mean(1)
    out = torch.stack(
        (states[:, 0], states[:, 1], states[:, 2:].mean(1), route.view(-1, 12).mean(1)),
        1,
    )
    if not torch.isfinite(out).all():
        raise ValueError("Nonfinite command likelihood")
    return out


def modules(pairs, sites):
    if not sites or len(set(sites)) != len(sites) or set(sites) - set(SITES):
        raise ValueError("Invalid projection list")
    return [pairs[int(s[1:])]["qv".index(s[0])] for s in sites]


@contextmanager
def restore(target, source, sites):
    saved = []
    try:
        for current, original in zip(
            modules(target, sites), modules(source, sites), strict=True
        ):
            saved.append((current, current.weight))
            current.weight = original.weight
        yield
    finally:
        for current, weight in reversed(saved):
            current.weight = weight


def response(engine, data, source, target, sites, baseline):
    with replace_outputs(modules(target, sites), modules(source, sites)):
        return (measure(engine, data) - baseline).tolist()


def probe(engine, data):
    from relay_edit import logits

    x = data[1][0][0]
    return logits(engine, x)


def save(engine, arm, record):
    path = LAB / name(arm)
    fp = fingerprint(engine.model)
    if fp in record["sources"].values():
        raise RuntimeError("Expected a distinct hybrid")
    info = {**record, "model": fp}
    if path.exists():
        if (
            read(path / "restore.json") != info
            or read(path / "export.json")["digest"] != fp
        ):
            raise ValueError("Different restoration on resume")
        return fp
    tmp = path.with_name(path.name + ".partial")
    tmp.mkdir(exist_ok=True)
    store(engine, tmp)
    ref = LAB / label(SEED, FIT)
    exported = read(tmp / "export.json")
    if exported["digest"] != fp or any(
        exported[k] != read(ref / "export.json")[k] for k in ("bytes", "parameters")
    ):
        raise RuntimeError("Changed export")
    write(tmp / "width.json", read(ref / "width.json"))
    write(tmp / "restore.json", info)
    tmp.rename(path)
    return fp


def scan():
    import torch

    cfg = metadata()
    original, a = load_checked(label(SEED, "base"))
    engine, b = load_checked(label(SEED, FIT))
    if cfg["sources"] != {"base": a, FIT: b}:
        raise ValueError("Wrong source fingerprint")
    source, target = projections(original), projections(engine)
    with transplant(target, source, LAYERS):
        if fingerprint(engine.model) != a:
            raise ValueError("Differences outside the 12 mapped matrices")
    with torch.inference_mode():
        discovery = batches(engine.tok, "fit")
        baseline = measure(engine, discovery)
        before = probe(engine, discovery)
        effects = {}
        for site in SITES:
            effects[site] = response(
                engine, discovery, source, target, [site], baseline
            )
            print("Screened", site, flush=True)
        arms = selection(effects)
        locked = {"spec": cfg, "effects": effects, "arms": arms}
        if SELECTION.exists() and read(SELECTION) != locked:
            raise RuntimeError("Changed frozen selection")
        write(SELECTION, locked)
        print("Selected", arms, flush=True)
        rep = batches(engine.tok, "replicate")
        ref = measure(engine, rep)
        singles = {
            s: response(engine, rep, source, target, [s], ref)
            for pair in arms.values()
            for s in pair
        }
        joint = {}
        exports = {}
        for arm, sites in arms.items():
            joint[arm] = response(engine, rep, source, target, sites, ref)
            with restore(target, source, sites):
                after = measure(engine, rep)
                if (after - ref).tolist() != joint[arm]:
                    raise RuntimeError(
                        "Projection replacement disagrees with weight change"
                    )
                exports[arm] = save(
                    engine,
                    arm,
                    {
                        "sources": cfg["sources"],
                        "selection": digest(locked),
                        "sites": sites,
                        "replay": after.tolist(),
                    },
                )
            if (
                not torch.equal(before, probe(engine, discovery))
                or not torch.equal(ref, measure(engine, rep))
                or fingerprint(engine.model) != b
                or fingerprint(original.model) != a
            ):
                raise RuntimeError("Projection rollback failed")
    if len(set(exports.values())) != len(ARMS):
        raise ValueError("Duplicate exports")
    for model, fp, key in ((original, a, "base"), (engine, b, FIT)):
        commands.evaluate(model, label(SEED, key), "test", fp, root=BASE)
        if fingerprint(model.model) != fp:
            raise RuntimeError("Command evaluation altered baseline")
    write(
        SCAN,
        {
            "selection": digest(locked),
            "singles": singles,
            "joint": joint,
            "baseline": ref.tolist(),
            "exports": exports,
        },
    )


def validate():
    cfg = metadata()
    saved = read(SELECTION)
    rep = read(SCAN)
    if (
        saved["spec"] != cfg
        or saved["arms"] != selection(saved["effects"])
        or rep["selection"] != digest(saved)
    ):
        raise ValueError("Invalid selection")
    n = COUNT["replicate"]
    means(rep["baseline"], n)
    fps = set(cfg["sources"].values())
    for arm, sites in saved["arms"].items():
        for s in sites:
            means(rep["singles"][s], n)
        means(rep["joint"][arm], n)
        path = LAB / name(arm)
        r = read(path / "restore.json")
        means(r["replay"], n)
        fp = rep["exports"][arm]
        if (
            fp in fps
            or r["model"] != fp
            or r["sources"] != cfg["sources"]
            or r["selection"] != rep["selection"]
            or r["sites"] != sites
            or read(path / "export.json")["digest"] != fp
            or any(
                abs(v - u - d) > 1e-5
                for x, y, z in zip(
                    r["replay"], rep["baseline"], rep["joint"][arm], strict=True
                )
                for v, u, d in zip(x, y, z, strict=True)
            )
        ):
            raise ValueError("Replay evidence changed")
        fps.add(fp)
    return saved, rep


def complete(arm):
    return ROOT / name(arm) / "complete.json"


def test(arm):
    import torch

    _, rep = validate()
    student = name(arm)
    engine, identity = load_checked(student)
    if identity != rep["exports"][arm]:
        raise RuntimeError("Wrong student")
    with torch.inference_mode():
        results = measure(engine, batches(engine.tok, "replicate"))
        if results.tolist() != read(LAB / student / "restore.json")["replay"]:
            raise RuntimeError("Reloaded model differs from weight intervention")
    answers = {
        split: digest(collect(engine, student, identity, split, "direct"))
        for split in (FINAL, NEW)
    }
    commands.evaluate(engine, student, "test", identity, root=BASE)
    decisions = read(BASE / student / "test.json")
    if fingerprint(engine.model) != identity or decisions["model"] != identity:
        raise ValueError("Changed model")
    write(
        complete(arm),
        {
            "model": identity,
            "study": digest(rep),
            "routes": answers,
            "commands": digest(decisions),
        },
    )


def jobs():
    from campaign import Work
    from policy_public import job as mcp

    yield Work(
        f"restore-scan-{SEED}",
        SCAN,
        ("./torch-run", "route_restore.py", "scan"),
        tuple(marker(SEED, k) for k in ("base", FIT)),
    )
    for arm in ARMS:
        yield Work(
            "restore-test-" + arm,
            complete(arm),
            ("./torch-run", "route_restore.py", arm),
            (SCAN,),
        )
        yield mcp(name(arm))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=["scan", *ARMS])
    key = p.parse_args().arm
    scan() if key == "scan" else test(key)
