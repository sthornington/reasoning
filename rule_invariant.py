"""Learn a clue readout with a matched penalty for equivalent statements."""

import math

import rule_factor as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

g, r, t, p = f.g, f.r, f.t, f.p
DONE = r.ROOT / "invariance.json"
PENALTY = 4.0
FILES = r.INVARIANT
PLAIN, TIED, REVERSE = FILES


def transform(text, *, complement):
    people = f.names.roles(text)

    def rewrite(match):
        pair = match[2], match[3]
        if complement:
            pair = tuple(name for name in people if name not in pair)
        listed = set(pair)
        for name in people:
            original = (name in match.groups()[1:]) != bool(match[1])
            changed = (name in listed) == bool(match[1])
            if (original == changed) != complement:
                raise ValueError("Unexpected truth change")
        return f"The holder is {'' if match[1] else 'not '}one of [{', '.join(pair)}]."

    text, n = f.names.CLAIM.subn(rewrite, text)
    if n != 4:
        raise ValueError("Wrong claim count")
    return text


def paired(rows):
    locations = {q: i for i, (q, _, _) in enumerate(rows)}
    rewrites, links = [], []
    for i, (q, correct, displaced) in enumerate(rows):
        eq = transform(q, complement=True)
        rev = transform(q, complement=False)
        if (
            eq in locations
            or f.names.solve(eq) != r.NAMES[correct]
            or f.names.solve(rev) != r.NAMES[rows[i ^ 1][1]]
        ):
            raise ValueError("Invalid equivalent or opposite")
        rewrites.append((eq, correct, displaced))
        if rev in locations:
            partner = locations[rev]
            if partner % 2 != i % 2 or rows[partner][1] != rows[i ^ 1][1]:
                raise ValueError("Mismatched polarity")
            links.append((i, partner))
    if (
        len(rows) != 1728
        or len({q for q, _, _ in rewrites}) != len(rows)
        or len(links) != 1632
        or set(links) != {(b, a) for a, b in links}
    ):
        raise ValueError("Incomplete training contrast")
    return rewrites, links


def config():
    cfg, _, rows, prior = f.config()
    doc = read(f.DONE)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Previous product changed")
    f.validate(cfg, doc["data"])
    eq, links = paired(rows)
    return (
        {
            **cfg,
            "equivalent": digest(eq),
            "partner": digest(links),
            "matched": len(links),
            "penalty": PENALTY,
            "control": doc["data"]["files"][f.BOTH]["sha256"],
            "invariance": 1,
        },
        rows,
        eq,
        links,
        prior["channels"],
    )


def differences(a, sa, b, sb, links):
    """Compare readouts in logit units, then restore the common feature scale."""
    import torch

    if (
        a.ndim != 2
        or a.shape != b.shape
        or sa.shape != sb.shape
        or sa.shape != (len(a),)
        or (sa <= 0).any()
        or (sb <= 0).any()
    ):
        raise ValueError("Bad residual scales")
    i, j = torch.tensor(links, device=a.device).T

    def diff(other):
        scale = (sa[i] / sb[other]).sqrt()[:, None]
        return a[i] / scale - b[other] * scale

    same, opposite = diff(i), diff(j)
    energy = same.square().sum()
    cost = opposite.square().sum()
    if not 0 < float(energy) < math.inf or not 0 < float(cost) < math.inf:
        raise ValueError("Degenerate difference")
    opposite = opposite * (energy / cost).sqrt()
    if not torch.isclose(energy, opposite.square().sum(), rtol=1e-5):
        raise ValueError("Penalty energy mismatch")
    return same, opposite


def solve(x, y, same, opposite, ridge):
    """One feature covariance and fixed diagonal damping for all arms."""
    import torch

    if (
        x.ndim != 2
        or y.ndim != 2
        or len(y) != len(x)
        or same.shape != opposite.shape
        or same.ndim != 2
        or same.size(1) != x.size(1)
        or not 0 < ridge < math.inf
    ):
        raise ValueError("Incompatible designs")
    energy = x.square().sum(0)
    scale = (ridge * energy.clamp_min(0.01 * energy.mean()) + 1e-10).rsqrt()
    z = x * scale
    gram = z.T @ z
    gram.diagonal().add_(1)
    rhs = z.T @ y
    result = {}
    for k, diff in ((PLAIN, None), (TIED, same), (REVERSE, opposite)):
        system = gram
        if diff is not None:
            scaled = diff * scale
            system = gram + PENALTY * (scaled.T @ scaled)
        beta = torch.cholesky_solve(rhs, torch.linalg.cholesky(system))
        result[k] = beta.T * scale
        if not torch.isfinite(result[k]).all():
            raise ValueError("Nonfinite clue weights")
    return result


def train(engine, body, rows, eq, links, cfg):
    import torch

    x, sx = f.capture_prompts(engine, body, rows)
    y, sy = f.capture_prompts(engine, body, eq, replay=False)
    anchors = f.protected(engine, body)
    gate = f.original_fit(rows, x, sx, anchors)[:2]
    answers = torch.tensor([v[1] for v in rows], device=x.device)
    labels = [g.targets(answers, scale, len(r.NAMES))[1] for scale in (sx, sy)]
    features = torch.cat((torch.cat((x, y)) / math.sqrt(2 * f.COPIES), anchors))
    targets = torch.cat(
        (
            torch.cat(labels) / math.sqrt(2 * f.COPIES),
            features.new_zeros(len(anchors), len(r.NAMES)),
        )
    )
    u, v = differences(x, sx, y, sy, links)
    same, opposite = (d / math.sqrt(f.COPIES) for d in (u, v))
    fit = solve(features, targets, same, opposite, cfg["ridge"])
    metrics = {}
    for k, clue in fit.items():
        metrics[k] = [
            float((features @ clue.T - targets).square().sum()),
            float((same @ clue.T).square().sum()),
            float((opposite @ clue.T).square().sum()),
        ]
    return {k: torch.cat((gate, clue)) for k, clue in fit.items()}, metrics


def verify_bytes(before, after, start, stride, ids):
    """Compare the entire file around the individual Q4 up rows."""
    import numpy as np

    if (
        len(before) != len(after)
        or stride <= 0
        or not ids
        or list(ids) != sorted(set(ids))
    ):
        raise ValueError("Invalid byte ranges")
    last = 0
    for i in ids:
        lo = start + stride * i
        hi = lo + stride
        if (
            lo < last
            or hi > len(before)
            or not np.array_equal(before[last:lo], after[last:lo])
        ):
            raise ValueError("Changed bytes outside up rows")
        if np.array_equal(before[lo:hi], after[lo:hi]):
            raise ValueError("Unchanged clue row")
        last = hi
    if not np.array_equal(before[last:], after[last:]):
        raise ValueError("Unrelated trailing changes")


def experiment(engine, gg, body, cfg, rows, eq, links, info):
    import torch

    import bit_tensors

    fitted, metrics = train(engine, body, rows, eq, links, cfg)
    picks = [
        engine.tok.encode(" " + name, add_special_tokens=False)[0] for name in r.NAMES
    ]
    columns = g.inverse(engine.model.lm_head.weight[picks], body.norm.weight)
    original = t.core.remember(engine)[p.LAYER]
    source = gg.GGUFReader(str(t.path(r.BASE)))

    def load(k):
        book = gg.GGUFReader(str(t.path(k)))
        return tuple(bit_tensors.decode(v, "cuda") for v in p.values(book))

    control = load(f.BOTH)
    receipt = gg.GGUFReader(str(t.path(f.BOTH)))
    start = p.values(receipt)[1].data_offset
    stride = t.b.f.HIDDEN // p.BLOCK * 144
    # Reuse the earlier diagnostic panel only after all coefficients are frozen.
    (ids, pos), labels = f.s.payload(engine.tok, "replication", "cuda")
    keep = pos[0] % 8 < 4
    batch = ids, (pos[0][keep], pos[1][keep])

    def measure():
        return g.margins(engine, f.s.x.forward(body, batch), labels[keep])

    base = measure()
    previous = read(g.DONE)["data"]["measurements"]["replication"]["base"]
    if base != previous:
        raise ValueError("Changed unedited response")
    files = {}
    for k, coeff in fitted.items():
        change = g.edits(g.ONE, original, coeff, columns, info)
        sha = p.pack(gg, source, t.path(k), info["block"], info["ids"], change, cfg)
        verify_bytes(
            receipt.data, gg.GGUFReader(str(t.path(k))).data, start, stride, info["ids"]
        )
        tensors = load(k)
        if (
            not torch.equal(tensors[0], control[0])
            or not torch.equal(tensors[2], control[2])
            or torch.equal(tensors[1], control[1])
        ):
            raise ValueError("Did not isolate the clue readout")
        with t.rollback(engine):
            t.core.assign(body.layers[p.LAYER], tensors)
            margins = measure()
            t.core.assign(body.layers[p.LAYER], load(k))
            if margins != measure():
                raise ValueError("Reload changed preference")
        if measure() != base:
            raise ValueError("Weight rollback failed")
        files[k] = {"sha256": sha, "margins": margins, "cost": metrics[k]}
        print(k, "verified", flush=True)
    return files


def validate(cfg, files):
    if set(files) != set(FILES) or len({v["sha256"] for v in files.values()}) != 3:
        raise ValueError("Missing controls")
    for k, v in files.items():
        if (
            t.path(k).stat().st_size != cfg["bytes"]
            or len(v["sha256"]) != 64
            or v["sha256"] == cfg["control"]
            or len(v["margins"]) != 48
            or len(v["cost"]) != 3
            or not all(math.isfinite(x) for x in v["margins"])
            or not all(0 <= x < math.inf for x in v["cost"])
        ):
            raise ValueError("Invalid export")
    for i, k in enumerate((TIED, REVERSE), 1):
        if files[k]["cost"][i] > files[PLAIN]["cost"][i]:
            raise ValueError("Training penalty increased")


def verified():
    cfg = config()[0]
    doc = read(DONE)
    if doc["config"] != cfg or digest(doc["files"]) != doc["digest"]:
        raise ValueError("Changed invariance study")
    validate(cfg, doc["files"])
    return cfg, doc["files"]


def checked(k):
    cfg, files = verified()
    return {**cfg, "sha256": files[k]["sha256"]}


def job():
    from campaign import Work

    return Work(
        "rule-invariance",
        DONE,
        ("./torch-run", "rule_invariant.py"),
        (f.DONE, r.INPUTS),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, *inputs = config()

    def check():
        f.s.check_files(cfg)
        if checksum(t.path(f.BOTH)) != cfg["control"]:
            raise ValueError("Gate changed")

    check()
    with (
        torch.no_grad(),
        card_focus.deployed(t.b.SOURCE) as (engine, gg),
        f.s.recipient(engine, gg) as body,
    ):
        files = experiment(engine, gg, body, cfg, *inputs)
    check()
    if cfg != config()[0] or any(
        checksum(t.path(k)) != v["sha256"] for k, v in files.items()
    ):
        raise ValueError("Files changed")
    validate(cfg, files)
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    verified()


if __name__ == "__main__":
    run()
