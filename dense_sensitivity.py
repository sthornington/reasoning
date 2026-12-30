"""Sort rank-four updates by the signed response of verified continuations."""

import math
import random
from pathlib import Path

import dense_isolated_rows as iso
import rule_rank_sort as rank
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s = iso.s
d, q, r, f, c = s.d, s.q, s.r, s.f, s.c
p = f.p
ROOT = s.ROOT / "sensitivity"
DONE = ROOT / "fit.json"
WIDE = p.BASE
LAYOUTS = (WIDE, *f.LAYOUTS)
SORT, MATCH, ENERGY, OTHER = ARMS = ("signed", "matched", "energy", "opposite")
SAMPLE = "1dbc2259cd2eca9e1686b9953bcee0b9561f3781996977312c96f025f7647334"
NODES = [0.5 + sign / (2 * math.sqrt(3)) for sign in (-1, 1)]


def config():
    return {
        "driver": checksum(Path(__file__)),
        "sorter": checksum(Path(rank.__file__)),
        "source": c.setup()["reference"],
        "shared": read(s.DONE)["digest"],
        "isolated": read(iso.DONE)["digest"],
        "sample": SAMPLE,
        "points": NODES,
        "scale": 4,
        "sites": list(f.SITES),
        "methods": list(ARMS),
        "seed": rank.SEED,
    }


def adapter(k, arm):
    if k not in LAYOUTS or arm not in ARMS:
        raise ValueError("Unknown rank projection")
    return ROOT / (k + "-" + arm + ".gguf")


def nparams(k):
    adapter(k, SORT)
    return p.PARENT_ADAPTER // 2 if k == WIDE else f.COUNT // 2 + s.EXTRA


def balanced(scores):
    if set(scores) != set(rank.SKILLS):
        raise ValueError("Skill missing")
    return (
        sum(
            sum(scores[k] for k in group) / len(group)
            for group in (rank.TRANSFER, rank.NATIVE)
        )
        / 2
    )


def mean_logp(token_nll, ids, count):
    """Equal examples even if their continuations have different lengths."""
    if token_nll.ndim != 1 or token_nll.shape != ids.shape or not count:
        raise ValueError("Missing labels")
    freq = ids.bincount()
    if len(freq) != count or freq.min() < 1:
        raise ValueError("An example was lost")
    return -(token_nll / freq[ids]).sum() / count


def symmetrize(x):
    import torch

    if x.ndim != 3 or x.shape[-2:] != (4, 4) or not torch.isfinite(x).all():
        raise ValueError("Invalid sensitivity")
    return (x + x.transpose(1, 2)) / 2


def integrate(engine, batches, matrices):
    import torch
    import torch.nn.functional as F

    device = next(iter(batches.values()))[0].device
    sites = rank.SITES
    right = [q0.float().to(device) for q0, _ in matrices]
    left = [w.float().to(device) for _, w in matrices]
    rows = []
    for point in NODES:
        scores = {}
        for name, batch in batches.items():
            m = (
                torch.eye(4, device=device).repeat(len(sites), 1, 1) * point
            ).requires_grad_()
            factors = [(mix @ a, b) for mix, a, b in zip(m, left, right, strict=True)]
            with q.fit.attach(engine, sites, factors):
                logits = q.forward(engine, batch)
                ids, _, y = batch[1]
                loss = F.cross_entropy(logits, y, reduction="none")
                value = mean_logp(loss, ids, len(batch[0]))
                (grad,) = torch.autograd.grad(value, m)
                scores[name] = grad.detach().cpu().double()
            del factors, logits, loss, value
        rows.append(symmetrize(balanced(scores)))
        print("Integrated", round(point, 5), len(scores), "skills", flush=True)
    return sum(rows) / len(rows)


def choose(matrices, effects, energy):
    """Freeze three output spaces in the wider student's coordinates."""
    out = []
    for i, (_, w), grad in zip(rank.SITES, matrices, effects, strict=True):
        signed = rank.directions(w, grad, (1, 1))
        old = rank.directions(w, energy[i], (1, 1))
        out.append(
            {SORT: signed["sorted"], OTHER: signed["opposite"], ENERGY: old["sorted"]}
        )
    return out


def fit_layer(basis, w, axes, signs):

    # Rebuild a matched control for the recipient's own input factors.
    v = axes[SORT]
    control = rank.directions(w, v @ v.T, signs)["matched"]
    split, shares, error = rank.compress(
        basis,
        w,
        {
            "sorted": v,
            MATCH: control,
            OTHER: axes[OTHER],
            ENERGY: axes[ENERGY],
        },
    )
    for book in (split, shares):
        book[SORT] = book.pop("sorted")
    return {key: (a.half(), b.half()) for key, (a, b) in split.items()}, shares, error


def extend(pair, extra):
    """Preserve effective scales 2 and 1 with alpha 4 and total rank 6."""
    import torch

    a, b = pair
    x, y = extra
    if len(a) != 2 or len(x) != 4 or b.shape[1] != 2 or y.shape[1] != 4:
        raise ValueError("Wrong mixed ranks")
    ab = torch.cat((a, x))
    by = torch.cat((b.float() * 3, y.float() * 1.5), dim=1).half()
    if not torch.isfinite(by).all():
        raise ValueError("Invalid mixed output")
    for original, now in ((b, by[:, :2].double() / 3), (y, by[:, 2:].double() / 1.5)):
        if not (original.double() - now).norm() < 0.001 * original.double().norm():
            raise ValueError("Mixed factor scaling changed")
    return ab, by


def check_product(factors, original, mixed):
    """Check the original four-column portion after GGUF scaling and rounding."""
    import torch

    base = tuple(x.double() for x in original)
    size = rank.inner(base, base)
    parts = {}
    shares = {}
    for name, (left, right) in factors.items():
        pair = (left[:2].double(), right[:, :2].double() / (3 if mixed else 1))
        parts[name] = pair
        shares[name] = rank.inner(pair, pair) / size
    a, b = parts[SORT]
    x, y = parts[OTHER]
    piece = torch.cat([a, x, base[0]]), torch.cat([b, y, -base[1]], 1)
    error = math.sqrt(max(rank.inner(piece, piece) / size, 0))
    return {"error": error, "shares": shares}


def validate_product(entry):
    shares = entry["shares"]
    if (
        not 0 <= entry["error"] < 0.001
        or set(shares) != set(ARMS)
        or not all(0 < t <= 1.001 for t in shares.values())
        or abs(math.sqrt(shares[MATCH] / shares[SORT]) - 1) > 0.001
    ):
        raise ValueError("Mismatched rank projection")


def export(gg, k, plain, axes):
    import torch

    import down_lora

    if k == WIDE:
        recipient = plain
    else:
        if checksum(f.path(k, f.LIVE)) != f.records()["files"][f.key(k, f.LIVE)]:
            raise ValueError("Compact source changed")
        recipient = r.factors(
            gg, f.path(k, f.LIVE), {"widths": [f.f.WIDTH] * 26}, device="cpu"
        )
        bank = gg.GGUFReader(str(iso.path(k)))
        if float(bank.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 4:
            raise ValueError("Wrong extra scale")
        extra = {t.name: torch.from_numpy(t.data.copy()) for t in bank.tensors}
    files = {}
    split = {arm: [] for arm in ARMS}
    geometry = []
    rng = random.Random(rank.SEED)
    for i, (_, orig), (a, b), projectors in zip(
        rank.SITES, plain, recipient, axes, strict=True
    ):
        if not torch.equal(b, orig):
            raise ValueError("Output basis changed between widths")
        basis, w = rank.thin(a, b)
        fitted, _, _ = fit_layer(basis, w, projectors, rng.choices([-1, 1], k=2))
        mixed = k != WIDE and i == d.SITE
        if mixed:
            other = tuple(extra[name] for name in f.f.names(i))
            fitted = {name: extend(pair, other) for name, pair in fitted.items()}
        geometry.append(check_product(fitted, (a, b), mixed))
        validate_product(geometry[-1])
        for arm, pair in fitted.items():
            split[arm].append(pair)
    result = {}
    for arm, params in split.items():
        dest = adapter(k, arm)
        restored = down_lora.export(gg, dest, params, layers=rank.SITES, alpha=4)
        if sum(x.numel() for pair in restored for x in pair) != nparams(k):
            raise ValueError("Parameter inventory changed")
        if k == WIDE:
            result[arm] = [(a.cuda(), b.cuda()) for a, b in restored]
        files[arm] = {"sha256": checksum(dest), "bytes": dest.stat().st_size}
    return result, geometry, files


def means(batch, record):
    import torch

    _, losses = record
    ids = batch[1][0].cpu()
    return -float(
        mean_logp(torch.tensor(losses, dtype=torch.float64), ids, len(batch[0]))
    )


def predict(engine, batches, factors=None):
    from contextlib import nullcontext

    with (
        q.fit.attach(engine, rank.SITES, factors)
        if factors is not None
        else nullcontext()
    ):
        return {k: rank.predictions(engine, batch) for k, batch in batches.items()}


def audit(engine, batches, plain, reloaded):
    baseline = predict(engine, batches)
    scores = {}
    for arm, factors in {"off": None, "full": plain, **reloaded}.items():
        result = baseline if arm == "off" else predict(engine, batches, factors)
        scores[arm] = {}
        for k, obs in result.items():
            changes = sum(x != y for x, y in zip(baseline[k][0], obs[0], strict=True))
            scores[arm][k] = [len(obs[0]), changes, means(batches[k], obs)]
    if predict(engine, batches) != baseline:
        raise ValueError("Reasoning predictions did not replay")
    return scores


def validate(data):
    if set(data["geometry"]) != set(LAYOUTS) or set(data["files"]) != set(LAYOUTS):
        raise ValueError("Incomplete projections")
    for k in LAYOUTS:
        if len(data["geometry"][k]) != len(rank.SITES):
            raise ValueError("Incorrect layer count")
        for entry in data["geometry"][k]:
            validate_product(entry)
        files = data["files"][k]
        if (
            set(files) != set(ARMS)
            or len({rec["sha256"] for rec in files.values()}) != len(ARMS)
            or len({rec["bytes"] for rec in files.values()}) != 1
            or not 2 * nparams(k) < files[SORT]["bytes"] < 2 * nparams(k) + 65536
        ):
            raise ValueError("Invalid export sizes")
    scores = data["scores"]
    if set(scores) != {"off", "full", *ARMS} or any(
        set(row) != set(rank.SKILLS) for row in scores.values()
    ):
        raise ValueError("Missing skills")
    for arm, record in scores.items():
        for name, (n, changed, loss) in record.items():
            if (
                n != scores["off"][name][0]
                or n <= 0
                or not 0 <= changed <= n
                or (arm == "off" and changed)
                or not 0 <= loss < math.inf
            ):
                raise ValueError("Invalid check predictions")
    if set(data["effect"]) != {"estimate", "actual"} or not all(
        math.isfinite(x) for x in data["effect"].values()
    ):
        raise ValueError("Invalid estimated response")


def records(file=DONE):
    data = c.load(file, config())
    validate(data)
    for k, files in data["files"].items():
        for arm, rec in files.items():
            dest = adapter(k, arm)
            if dest.stat().st_size != rec["bytes"] or checksum(dest) != rec["sha256"]:
                raise ValueError("Changed projection")
    return data


def main():
    import torch

    if DONE.exists():
        return records()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    samples = rank.samples()
    if digest(samples) != SAMPLE or rank.SITES != list(f.SITES):
        raise ValueError("Changed calibration pairs or layers")
    iso.records()
    gg, engine = d.load_parent()
    before = q.m.base.fingerprint(engine.model)
    plain = r.factors(gg, c.TOOL, {"widths": [q.m.WIDTH] * 26}, device="cpu")
    active = [(a.cuda(), b.cuda()) for a, b in plain]
    matrices = [rank.thin(a, b) for a, b in plain]
    train = {k: q.pack(engine, x) for k, x in samples[0].items()}
    effects = integrate(engine, train, matrices)
    geometry, files = {}, {}
    with torch.no_grad():
        weights = [w.float().cuda() for _, w in matrices]
        energy, full = rank.observe(engine, train, active, weights)
        off = predict(engine, train)
        actual = balanced(
            {
                k: means(batch, off[k]) - means(batch, full[k])
                for k, batch in train.items()
            }
        )
        estimate = float(effects.diagonal(dim1=1, dim2=2).sum())
        axes = choose(matrices, effects, energy)
        for k in LAYOUTS:
            saved, geometry[k], files[k] = export(gg, k, plain, axes)
            if k == WIDE:
                reloaded = saved
            print("Verified all projections", k, flush=True)
        test = {k: q.pack(engine, x) for k, x in samples[1].items()}
        scores = audit(engine, test, active, reloaded)
    if before != q.m.base.fingerprint(engine.model) or cfg != config():
        raise ValueError("Source changed")
    c.verify_source()
    iso.records()
    data = {
        "files": files,
        "geometry": geometry,
        "effect": {"estimate": estimate, "actual": actual},
        "scores": scores,
    }
    c.save(DONE, cfg, data, records)
    print(
        "Verified",
        data["effect"],
        {key: balanced({k: x[2] for k, x in t.items()}) for key, t in scores.items()},
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "signed-rank-fit",
        DONE,
        ("./torch-run", "dense_sensitivity.py"),
        (iso.DONE, rank.DONE, s.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main()
