"""Separate the input and output subspaces learned by a refitted packed adapter."""

import math
from contextlib import ExitStack

import rule_pair_distill as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, q, m, mix = p.s, p.q, p.trade.m, p.mix
rank = m.narrow.rank
ROOT = p.ROOT / "spaces"
DONE = ROOT / "spaces.json"
PARENT = p.ARMS[0]
ARMS = ("span-input", "span-output", "span-both", "span-flip")
reset = "span-restored"
CONTROLS = {
    k: (PARENT, p.PARENT, p.ARMS[1], s.PARENT, mix.WIDE, *(a for a in ARMS if a != k))
    for k in ARMS
}
PANELS = ("selection", "check", "reworded")
ROUTES = {"database": (4, m.c.FACT), "archive": (3, m.c.WEB)}
POSITIONS = ("earlier", "last", "exchange")
FILES = (p.PARENT, PARENT, *ARMS)


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown subspace")
    return ROOT / (name + ".gguf")


def model(name):
    path(name)
    return p.model(PARENT)


def job():
    from campaign import Work

    return Work(
        "rule-pair-spaces", DONE, ("./torch-run", "rule_pair_spaces.py"), (p.DONE,)
    )


def config():
    return {
        "version": 1,
        "paired": read(p.DONE)["digest"],
        "material": digest(m.turns.material()),
        "arms": list(ARMS),
        "sites": p.anchor.SITES,
        "batch": m.BATCH,
    }


def project(rows, old):
    """Project rows to a full-rank basis without depending on its coordinates."""
    import torch

    if (
        rows.ndim != 2
        or rows.shape != old.shape
        or len(old) > old.shape[1]
        or int(torch.linalg.matrix_rank(old)) != len(old)
    ):
        raise ValueError("Unexpected rank")
    basis = torch.linalg.qr(old.T, mode="reduced").Q
    return (rows @ basis) @ basis.T


def pieces(start, fit):
    a0, b0 = start
    a, b = fit
    x = project(a, a0)
    y = project(b.T, b0.T).T
    return [(x, b), (a, y), (x, y), (2 * x - a, b)]


def norm(pair):
    return math.sqrt(max(0, rank.inner(pair, pair)))


def distance(x, y):
    return math.sqrt(max(0, rank.inner(x, x) + rank.inner(y, y) - 2 * rank.inner(x, y)))


def edit(start, fit):
    def cpu(pair):
        return tuple(v.detach().cpu().double() for v in pair)

    base, ref = map(cpu, (start, fit))
    changed = distance(base, ref)
    if not changed > 0:
        raise ValueError("Missing refit")
    a, b = ref
    edits = pieces(base, ref)
    x, y = edits[2]
    # Pythagoras in the four input/output blocks of the effective update.
    parts = [
        distance(base, (x, y)),
        norm((a - x, y)),
        norm((x, b - y)),
        norm((a - x, b - y)),
    ]
    shares = [(v / changed) ** 2 for v in parts]
    if (
        abs(sum(shares) - 1) > 1e-6
        or abs(distance(base, edits[3]) / changed - 1) > 1e-6
    ):
        raise ValueError("Incorrect decomposition")
    weights = [tuple(v.half().to(fit[0].device) for v in pair) for pair in edits]
    stored = [cpu(pair) for pair in weights]
    measured = [distance(base, pair) / changed for pair in stored]
    if abs(measured[3] - 1) > 0.001 or abs(norm(stored[3]) / norm(ref) - 1) > 0.001:
        raise ValueError("Reflected update changed strength")
    if any(distance(u, v) / changed > 0.01 for u, v in zip(edits, stored, strict=True)):
        raise ValueError("Excess precision loss")
    return weights, [*shares, *measured]


def candidates(base, fit):
    result = {k: [] for k in ARMS}
    stats = []
    for x, y in zip(base, fit, strict=True):
        options, row = edit(x, y)
        for k, option in zip(ARMS, options, strict=True):
            result[k].append(option)
        stats.append(row)
    return result, stats


def tasks(tok):
    material = m.turns.material()
    for blocks in material:
        for g in blocks:
            for kind, (j, _) in ROUTES.items():
                x, y = g[j], g[5]
                changed = [
                    i
                    for i, (a, b) in enumerate(
                        zip(x["user"].splitlines(), y["user"].splitlines(), strict=True)
                    )
                    if a != b
                ]
                if (
                    x["system"] != y["system"]
                    or len(changed) != 1
                    or changed[0] not in ((1, 2) if kind == "database" else (3,))
                ):
                    raise ValueError("Unmatched evidence pair")
    train, check = m.turns.encode(tok, material)
    size = len(m.turns.KINDS)
    groups = {}
    for panel, rows, offset, stride in (
        ("selection", train, 0, 2),
        ("check", check, 0, 4),
        ("reworded", check, 1, 4),
    ):
        groups[panel] = {}
        for route, (j, token) in ROUTES.items():
            pairs = []
            for idx in range(offset * size, len(rows), stride * size):
                _, a, x = rows[idx + j]
                _, b, y = rows[idx + 5]
                if x[0] != token or y[0] not in (57445, 14089):
                    raise ValueError("Mismatched action target")
                pairs.extend([(a, x[:1]), (b, y[:1])])
            if len(pairs) != 24:
                raise ValueError("Wrong set of contrasts")
            groups[panel][route] = pairs
    return groups


def substitute(old, new, index, mode):
    """Install a different adapter response at the decision or its causal prefix."""

    adapter = q.fit.down_lora.adapter
    if mode not in POSITIONS:
        raise ValueError("Unknown replacement")

    def intervene(module, args, out):
        x = args[0]
        prior = adapter(x, *old)
        updated = adapter(x, *new)
        if mode == "earlier":
            updated[index] = prior[index]
            return out + updated
        if mode == "last":
            prior[index] = updated[index]
        else:
            source = prior[index].float()
            difference = updated[index].float() - source
            opposite = difference.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
            prior[index] = (source + opposite).to(prior)
        return out + prior

    return intervene


def outcome(logits, labels):
    """Measure full-vocabulary success and compare the same two tokens on both inputs."""
    import torch

    rows = []
    winners = logits.argmax(1)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    for idx, (tool, answer) in enumerate(labels.view(-1, 2).tolist()):
        u, v = 2 * idx, 2 * idx + 1
        rows.append(
            [
                float(logits[u, tool] - logits[u, answer]),
                float(logits[v, tool] - logits[v, answer]),
                int(winners[u]) == tool,
                int(winners[v]) == answer,
                int(winners[u]) in (57445, 14089),
                int(winners[v]) in (m.c.FACT, m.c.WEB),
            ]
        )
    return rows


def probe(engine, sets, weights, mode):
    data = {}
    for panel, tasks_ in sets.items():
        data[panel] = {}
        for route, items in tasks_.items():
            lines = []
            for i in range(0, len(items), m.BATCH):
                batch = q.pack(engine, items[i : i + m.BATCH])
                rows, pos, labels = batch[1]
                with ExitStack() as stack:
                    if mode in POSITIONS:
                        layers = q.core.layers_of(engine)
                        for j, x, y in zip(
                            p.anchor.SITES,
                            weights[ARMS[0]],
                            weights[PARENT],
                            strict=True,
                        ):
                            fn = substitute(x, y, (rows, pos), mode)
                            stack.enter_context(
                                layers[j].mlp.down_proj.register_forward_hook(fn)
                            )
                    else:
                        stack.enter_context(
                            q.fit.attach(engine, p.anchor.SITES, weights[mode])
                        )
                    lines.extend(outcome(q.forward(engine, batch), labels))
            data[panel][route] = lines
    return data


def validate_probe(data):
    if set(data) != set(PANELS):
        raise ValueError("Missing panel")
    for routes in data.values():
        if set(routes) != set(ROUTES):
            raise ValueError("Missing route")
        for rows in routes.values():
            if len(rows) != 12 or not all(
                len(r) == 6
                and all(math.isfinite(x) for x in r[:2])
                and all(type(x) is bool for x in r[2:])
                and not (r[2] and r[4] or r[3] and r[5])
                and (not r[2] or r[0] >= 0)
                and (not r[3] or r[1] <= 0)
                for r in rows
            ):
                raise ValueError("Invalid first action")


def validate(data, base, ref):
    if set(data["files"]) != set(ARMS) or set(data["probe"]) != {*FILES, *POSITIONS}:
        raise ValueError("Missing subspace tests")
    if len(data["geometry"]) != len(p.anchor.SITES):
        raise ValueError("Missing layer geometry")
    for row in data["geometry"]:
        if (
            len(row) != 8
            or not all(0 <= x <= 1.001 for x in row)
            or abs(sum(row[:4]) - 1) > 1e-6
            or abs(row[-1] - 1) > 0.001
        ):
            raise ValueError("Invalid energy split")
    for d in data["probe"].values():
        validate_probe(d)
    for k, v in data["files"].items():
        if (
            any(
                v[key] != base[key]
                for key in ("model", "widths", "bytes", "parameters", "adapter")
            )
            or v["adapter"] != path(k).stat().st_size
            or v["bytes"] != v["adapter"] + model(k).stat().st_size
        ):
            raise ValueError("Changed size or base")
        if set(v["tests"]) != set(m.STAGES):
            raise ValueError("Missing full-response diagnostics")
        for rows in v["tests"].values():
            mix.validate(rows)
    if len({v["sha256"] for v in [base, ref, *data["files"].values()]}) != 6:
        raise ValueError("Identical adapter")


def records(file=None):
    doc = read(file or DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed experiment")
    validate(
        doc["data"],
        s.records()["files"][p.PARENT],
        read(p.DONE)["data"]["files"][PARENT],
    )
    return doc["data"]


def checked(file=None):
    data = records(file)
    if checksum(model(ARMS[0])) != data["files"][ARMS[0]]["model"] or any(
        checksum(path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Corrupt export")
    return data


def experiment(engine, gg, base, ref):
    original = p.factors(gg, s.path(p.PARENT), base)
    trained = p.factors(gg, p.path(PARENT), ref)
    weights, geometry = candidates(original, trained)
    weights.update({p.PARENT: original, PARENT: trained})
    probes = tasks(engine.tok)
    panels = mix.prepare(engine)
    book = q.m.base.decode(gg, model(ARMS[0]), base["model"])
    data = {"geometry": geometry, "probe": {}, "files": {}}

    def measure(k):
        with q.fit.attach(engine, p.anchor.SITES, weights[k]):
            return {name: mix.measure(engine, split) for name, split in panels.items()}

    with p.trade.b.f.apply(engine, book, [], sites=[]):
        for k, v in ((p.PARENT, base), (PARENT, ref)):
            if measure(k) != v["tests"]:
                raise ValueError("Failed starting replay")
        for mode in (*FILES, *POSITIONS):
            data["probe"][mode] = probe(engine, probes, weights, mode)
            validate_probe(data["probe"][mode])
            print("Paired evidence", mode, flush=True)
        for k in ARMS:
            weights[k] = q.fit.down_lora.export(
                gg, path(k), weights[k], layers=p.anchor.SITES, alpha=8
            )
            if probe(engine, probes, weights, k) != data["probe"][k]:
                raise ValueError("Decision changed after export")
            data["files"][k] = {
                **{
                    c: base[c]
                    for c in ("model", "widths", "bytes", "parameters", "adapter")
                },
                "sha256": checksum(path(k)),
                "tests": measure(k),
            }
            print("Verified subspace", k, flush=True)
        if (
            measure(p.PARENT) != base["tests"]
            or probe(engine, probes, weights, PARENT) != data["probe"][PARENT]
        ):
            raise ValueError("Rollback failed")
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    base = s.checked()["files"][p.PARENT]
    ref = p.checked()["files"][PARENT]
    gg, src, sha, engine = mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = experiment(engine, gg, base, ref)
    if (
        cfg != config()
        or checksum(src) != sha
        or fingerprint != q.m.base.fingerprint(engine.model)
    ):
        raise ValueError("Wider rollback failed")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified subspace edits and rollback", flush=True)


if __name__ == "__main__":
    run()
