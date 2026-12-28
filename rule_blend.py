"""Fit one fixed operator to two frozen responses on disjoint teaching tasks."""

import math
from contextlib import ExitStack

import continue_command as cc
import rule_match as m
from inquiry import write
from skills_probe import digest
from width_study import read

p, f, r, s = m.p, m.f, m.r, m.s
FIT, AVG, SWAP, SMALL, SMALL_AVG = r.BLEND
RANKS = {FIT: 7, AVG: 7, SWAP: 7, SMALL: 4, SMALL_AVG: 4}
SIGNS = {FIT: 1, AVG: 0, SWAP: -1, SMALL: 1, SMALL_AVG: 0}
DONORS = (m.COMMAND, m.FLIP)
RIDGE = 0.05
DONE = f.marker(FIT)


def job():
    from campaign import Work

    return Work(
        "rule-blend-fit",
        DONE,
        ("./torch-run", "rule_blend.py"),
        (m.DONE, f.marker(p.PARENT), r.marker("teacher", "train"), r.INPUTS),
    )


def config():
    source = m.checked()["files"]
    return {
        **p.config(),
        "blend": 1,
        "donors": {k: source[k] for k in DONORS},
        "commands": m.SAMPLES,
        "train": r.TOKENS["train"],
        "replication": r.TOKENS["replication"],
        "suffixes": list(cc.SUFFIXES),
        "ridge": RIDGE,
        "ranks": RANKS,
        "signs": SIGNS,
    }


def samples(tok):
    """Return token ids, sampled positions, position weight and donor sign."""
    tool = m.examples(tok)
    cfg, pairs = f.configuration(p.PARENT)
    if cfg["coverage"] != {"logic": 36, "riddle": 36} or len(tool) != 48:
        raise ValueError("Changed teaching coverage")
    long = r.cached("train", "deliberating")

    def direct(prompt, answer, weight, sign):
        pos = [len(prompt) // 2, *range(len(prompt) - 1, len(prompt) + len(answer) - 1)]
        return prompt + answer[:-1], pos, weight / len(pos), sign

    rows = [direct(q, a, 0.25 / 24, 1) for q, a in tool]
    for group, targets in zip(pairs, f.encode(tok, pairs, False), strict=True):
        for (_, text, _), (prompt, answer) in zip(group, targets, strict=True):
            rows.append(direct(prompt, answer, 0.125 / 72, -1))
            q = long[r.live.DIRECT, text]
            pos = [len(q) * j // 4 for j in (1, 2, 3)] + [len(q) - 1]
            rows.append((q, pos, 0.125 / 72 / 4, -1))
    if sum(len(v[1]) for v in rows) != 1636 or any(
        sorted(set(pos)) != pos or pos[-1] != len(ids) - 1 for ids, pos, _, _ in rows
    ):
        raise ValueError("Changed sampling positions")
    return rows


def capture(body, sites, batch):
    states = {}

    def record(site):
        def hook(module, args):
            if site in states:
                raise ValueError("Repeated projection")
            states[site] = args[0][batch[1]].detach()

        return hook

    with ExitStack() as hooks:
        for site in sites:
            proj = body.layers[site].mlp.down_proj
            hooks.callback(proj.register_forward_pre_hook(record(site)).remove)
        before = s.x.forward(body, batch)
    if list(states) != sites:
        raise ValueError("Missing input states")
    return before, states


def training(tok, body, sites, device):
    import torch

    items = samples(tok)
    layers = {i: [] for i in sites}
    weights, signs = [], []
    for j in range(0, len(items), p.BATCH):
        chunk = items[j : j + p.BATCH]
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x, device=device) for x, *_ in chunk],
            batch_first=True,
            padding_value=tok.pad_token_id,
        )
        indices = []
        for n, (_, pos, weight, sign) in enumerate(chunk):
            indices.extend((n, t) for t in pos)
            weights.extend([weight] * len(pos))
            signs.extend([sign] * len(pos))
        _, features = capture(body, sites, (ids, tuple(ids.new_tensor(indices).T)))
        for site in sites:
            layers[site].append(features[site])
    w = torch.tensor(weights, device=device, dtype=torch.double)
    z = torch.tensor(signs, device=device)
    if any(abs(float(w[z == k].sum()) - 0.5) > 1e-10 for k in (-1, 1)):
        raise ValueError("Unbalanced teaching")
    return {k: torch.cat(v) for k, v in layers.items()}, w, z


def solve(x, weights, signs, donors):
    """Dual ridge toward the mean followed by exact reduced-rank projection."""
    import torch

    x = x.double() * weights.sqrt()[:, None]
    if (
        x.ndim != 2
        or weights.shape != signs.shape
        or len(x) != len(signs)
        or not (weights > 0).all()
        or not (signs.abs() == 1).all()
    ):
        raise ValueError("Invalid training rows")
    (a, b), (c, d) = [tuple(v.double() for v in pair) for pair in donors]
    q, upper = torch.linalg.qr(torch.cat([b, d], 1))
    left = upper[:, : len(a)] @ a
    right = upper[:, len(a) :] @ c
    center = (left.T + right.T) / 2
    residual = (x @ ((left.T - right.T) / 2)) * signs[:, None]
    damping = RIDGE * x.square().sum() / len(x)
    if not float(damping) > 0:
        raise ValueError("Zero input features")
    kernel = x @ x.T
    kernel.diagonal().add_(damping)
    delta = x.T @ torch.linalg.solve(kernel, residual)
    result = {}
    for sign in (-1, 0, 1):
        matrix = center + sign * delta
        y = x @ matrix
        _, u = torch.linalg.eigh(y.T @ y + damping * (matrix.T @ matrix))
        for k in r.BLEND:
            if SIGNS[k] != sign:
                continue
            keep = u[:, -RANKS[k] :]
            first = (matrix @ keep).T
            scale = first.norm(dim=1).sqrt()
            if not (torch.isfinite(scale) & (scale > 0)).all():
                raise ValueError("Deficient response")
            result[k] = ((first / scale[:, None]).half(), ((q @ keep) * scale).half())
    return result


def errors(states, donors, files):
    """Unscaled squared errors and donor distance on exactly the same inputs."""
    inputs = states.double()

    def response(pair):
        a, b = pair
        return (inputs @ a.double().T) @ b.double().T

    target, other = map(response, donors)
    return {
        "distance": float((target - other).square().sum()),
        **{
            k: float((response(pair) - target).square().sum())
            for k, pair in files.items()
        },
    }


def probes(tok, device):
    import torch

    rule, labels = s.payload(tok, "replication", device)
    batches = [p.web.batches(tok, device)[1], cc.batches(tok, device)[1], rule]
    seq = [
        v[: int(pos) + 1]
        for ids, (_, ends) in batches
        for v, pos in zip(ids, ends, strict=True)
    ]
    ids = torch.nn.utils.rnn.pad_sequence(
        seq, batch_first=True, padding_value=tok.pad_token_id
    )
    return (
        ids,
        (
            torch.arange(len(ids), device=device),
            ids.new_tensor([len(x) - 1 for x in seq]),
        ),
    ), labels


def readout(head, hidden, labels):
    start, argument, rules = hidden.split([48, 48, 96])
    scores = head(rules).float().gather(1, labels)
    return {
        "web": p.web.measure(head(start)),
        "argument": cc.measure(head(argument)),
        "rules": (scores[:, 0] - scores[:, 1]).tolist(),
    }


def trial(engine, gg, body, cfg):
    import torch

    sites = cfg["layers"]
    donors = [p.split.load(gg, k, cfg["donors"][k], "cuda") for k in DONORS]
    states, w, z = training(engine.tok, body, sites, "cuda")
    params = {k: [] for k in r.BLEND}
    for j, site in enumerate(sites):
        updates = solve(states.pop(site), w, z, [v[j] for v in donors])
        for k, v in updates.items():
            params[k].append(v)
        print("Fit", site, flush=True)
    files, loaded = {}, {}
    for k, ps in params.items():
        files[k], loaded[k] = p.export(gg, k, sites, ps, rank=RANKS[k])
        if any(
            not torch.equal(a, b)
            for x, y in zip(ps, loaded[k], strict=True)
            for a, b in zip(x, y, strict=True)
        ):
            raise ValueError("Changed factors on reload")

    batch, labels = probes(engine.tok, "cuda")
    before, test = capture(body, sites, batch)
    layers = []
    for j, site in enumerate(sites):
        src = [v[j] for v in donors]
        current = {k: v[j] for k, v in loaded.items()}
        layers.append(
            {
                "site": site,
                "tools": errors(test[site][:96], src, current),
                "rules": errors(test[site][96:], src[::-1], current),
            }
        )

    def apply(ps):
        with f.install(body, sites, ps):
            return s.x.forward(body, batch)

    def score(hidden):
        return readout(engine.model.lm_head, hidden, labels)

    results = {"base": score(before)}
    for k, ps in zip(DONORS, donors, strict=True):
        results[k] = score(apply(ps))
    swaps = {}
    for k, ps in loaded.items():
        hidden = apply(ps)
        if not torch.equal(hidden, apply(params[k])) or torch.equal(before, hidden):
            raise ValueError("Failed deployment replay")
        results[k] = score(hidden)
        if k in (FIT, SWAP):
            other = SWAP if k == FIT else FIT
            swaps[k] = {}
            for j, site in enumerate(sites):
                mixed = ps.copy()
                mixed[j] = loaded[other][j]
                swaps[k][str(site)] = score(apply(mixed))
            if not torch.equal(hidden, apply(ps)):
                raise ValueError("Failed swap rollback")
        if not torch.equal(before, s.x.forward(body, batch)):
            raise ValueError("Failed base rollback")
        print("Checked", k, flush=True)
    return {"files": files, "layers": layers, "readouts": results, "swaps": swaps}


def validate(cfg, data):
    files = data["files"]
    if (
        set(files) != set(r.BLEND)
        or len({v["sha256"] for v in files.values()}) != len(r.BLEND)
        or [v["site"] for v in data["layers"]] != cfg["layers"]
        or set(data["readouts"]) != {"base", *DONORS, *r.BLEND}
        or set(data["swaps"]) != {FIT, SWAP}
    ):
        raise ValueError("Missing conditions")
    for k, v in files.items():
        count = RANKS[k] * len(cfg["layers"]) * (6144 + p.dl.HIDDEN)
        if (
            v["layers"] != cfg["layers"]
            or v["rank"] != RANKS[k]
            or v["alpha"] * p.dl.RANK != RANKS[k] * p.dl.ALPHA
            or v["adapter_parameters"] != count
            or not 2 * count <= v["bytes"] < 2 * (count + 4096)
            or f.path(k).stat().st_size != v["bytes"]
            or f.checksum(f.path(k)) != v["sha256"]
        ):
            raise ValueError("Changed deployment")
    for layer in data["layers"]:
        for name in ("tools", "rules"):
            v = layer[name]
            if (
                v.keys() != {"distance", *r.BLEND}
                or v["distance"] <= 0
                or not all(math.isfinite(x) and x >= 0 for x in v.values())
            ):
                raise ValueError("Invalid response comparison")
    probes = list(data["readouts"].values())
    for group in data["swaps"].values():
        if group.keys() != set(map(str, cfg["layers"])):
            raise ValueError("Missing reciprocal intervention")
        probes.extend(group.values())
    for probe in probes:
        p.web.validate_measure(probe["web"])
        cc.check_readout(probe["argument"])
        if len(probe["rules"]) != 96 or not all(
            math.isfinite(x) for x in probe["rules"]
        ):
            raise ValueError("Invalid puzzle measurement")


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed response study")
    validate(cfg, doc["data"])
    return doc["data"]


def run():
    cfg = config()
    data = p.execute(cfg, trial)
    if cfg != config():
        raise ValueError("Changed inputs")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
