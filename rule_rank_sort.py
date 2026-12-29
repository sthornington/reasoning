"""Sort teacher updates by activation energy on transfer versus preservation tasks."""

import math
from contextlib import ExitStack, contextmanager

import rule_anchor as anchor
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

fit, m = anchor.fit, anchor.m
ROOT = anchor.ROOT / "sort"
DONE = ROOT / "sorted.json"
ARMS = ("sorted", "opposite", "magnitude", "matched")
SITES = anchor.SITES
TRANSFER = m.inputs.KINDS
NATIVE = anchor.DIAGNOSTICS
SKILLS = TRANSFER + NATIVE
SIZES = (12, 6, 6, 6, 6, 2, 2)
PROBES = ("plain", *ARMS, "prompt", "response")
SEED = 810091
PARAMETERS = len(SITES) * 2 * (m.HIDDEN + m.WIDTH)


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown rank condition")
    return ROOT / (arm + ".gguf")


def job():
    from campaign import Work

    return Work(
        "rule-rank-sort",
        DONE,
        ("./torch-run", "rule_rank_sort.py"),
        (anchor.DONE, m.inputs.DONE),
    )


def samples():
    train, protected = anchor.material()
    used = {
        tuple(p) for step in [*train, protected] for batch in step for p, _ in batch
    }
    valid = anchor.native.checked()
    native = anchor.native.replace(fit.opening.checked(), valid, NATIVE)
    splits = []
    for j, cases in enumerate(m.inputs.checked()):
        groups = {name: [(p, t) for k, p, t in cases if k == name] for name in TRANSFER}
        for name in NATIVE:
            step = sorted(valid[name])[2 + j]
            idx = anchor.native.SKILLS[name]
            groups[name] = native[step][1][idx : idx + 2]
        if tuple(map(len, groups.values())) != SIZES:
            raise ValueError("Unbalanced skills")
        for group in groups.values():
            for p, _ in group:
                if tuple(p) in used:
                    raise ValueError("Overlapping prompts")
                used.add(tuple(p))
        splits.append(groups)
    if len(splits) != 2:
        raise ValueError("Missing replication")
    return splits


def config():
    files = anchor.checked()
    return {
        "version": 1,
        "source": files["plain"]["sha256"],
        "model": anchor.config()["model"],
        "data": digest(
            [read(m.inputs.DONE)["digest"], read(anchor.native.DONE)["digest"]]
        ),
        "sites": SITES,
        "seed": SEED,
        "rank": 2,
        "parameters": PARAMETERS,
    }


def thin(a, b):
    """Perform all basis changes in double precision in the four-dimensional span."""
    import torch

    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[0] != 4
        or b.shape[1] != 4
        or min(a.shape[1], b.shape[0]) < 4
    ):
        raise ValueError("Expected rank four")
    q, r = torch.linalg.qr(b.detach().cpu().double(), mode="reduced")
    w = r @ a.detach().cpu().double()
    if not torch.isfinite(w).all() or torch.linalg.matrix_rank(w) != 4:
        raise ValueError("Degenerate update")
    return q, w


def moment(x, lengths):
    if x.ndim != 2 or x.shape[1] != 4 or sum(lengths) != len(x) or min(lengths) < 1:
        raise ValueError("Incorrect response lengths")
    cov = sum(t.T @ t / len(t) for t in x.split(lengths))
    if not 0 < float(cov.trace()) < math.inf:
        raise ValueError("Inactive update")
    return cov / cov.trace()


def contrast(moments):
    if set(moments) != set(SKILLS):
        raise ValueError("Incomplete activation samples")

    def average(keys):
        return sum(moments[k] for k in keys) / len(keys)

    return average(TRANSFER) - average(NATIVE)


def directions(w, difference, signs):
    import torch

    if (
        difference.shape != (4, 4)
        or not torch.allclose(difference.T, difference)
        or len(signs) != 2
        or any(x not in (-1, 1) for x in signs)
    ):
        raise ValueError("Invalid contrast or signs")
    _, u = torch.linalg.eigh(difference)
    chosen, other = u[:, 2:], u[:, :2]
    energy = w @ w.T
    values, basis = torch.linalg.eigh(energy)
    lo, hi = values[:2].sum(), values[2:].sum()
    target = (chosen.T @ energy @ chosen).trace()
    if not 0 < lo < hi or not lo - 1e-9 * hi <= target <= hi + 1e-9 * hi:
        raise ValueError("Invalid spectral bounds")
    frac = ((target - lo) / (hi - lo)).clamp(0, 1)
    major = basis[:, 2:].flip(1)
    minor = basis[:, :2].flip(1)
    matched = frac.sqrt() * major + (1 - frac).sqrt() * minor * w.new_tensor(signs)
    out = {"sorted": chosen, "opposite": other, "magnitude": major, "matched": matched}
    for v in out.values():
        if not torch.allclose(v.T @ v, torch.eye(2, dtype=v.dtype), atol=1e-10):
            raise ValueError("Non-orthogonal split")
    if not torch.allclose(
        (matched.T @ energy @ matched).trace(), target, rtol=1e-9, atol=1e-12
    ):
        raise ValueError("Unmatched control")
    return out


def inner(first, second):
    """Frobenius product of two factored updates without building a dense matrix."""
    a, b = first
    c, d = second
    return ((b.T @ d) * (a @ c.T)).sum().item()


def compress(q, w, axes):
    import torch

    factors = {}
    for arm, v in axes.items():
        left = v.T @ w
        scale = left.norm(dim=1).sqrt()[:, None]
        factors[arm] = tuple(
            t.half().double() for t in (left / scale, (q @ v) * scale.T)
        )
    base = (w, q)
    size = inner(base, base)
    share = {k: inner(p, p) / size for k, p in factors.items()}
    a, b = factors["sorted"]
    c, d = factors["opposite"]
    error = (torch.cat((a, c, w)), torch.cat((b, d, -q), dim=1))
    delta = math.sqrt(max(0, inner(error, error) / size))
    if (
        not delta < 0.001
        or abs(math.sqrt(share["matched"] / share["sorted"]) - 1) > 0.001
    ):
        raise ValueError("Precision changed the split")
    return factors, share, delta


def original(gg, device, name="plain"):
    import torch

    f = gg.GGUFReader(str(anchor.path(name)))
    book = {t.name: t.data for t in f.tensors}
    if (
        len(book) != 2 * len(SITES)
        or float(f.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8
    ):
        raise ValueError("Wrong adapter")
    return [
        tuple(
            torch.from_numpy(book[m.base.b.f.o.names(i)[2] + ext].copy()).to(device)
            for ext in (".lora_a", ".lora_b")
        )
        for i in SITES
    ]


def detached(batch, hidden):
    """Capture small coordinates on just the positions predicting a response."""
    rows, pos, _ = batch[1]
    return hidden[rows, pos]


@contextmanager
def measurement(engine, batch, weights, moments):
    layers = m.base.core.layers_of(engine)
    lengths = batch[1][0].bincount().tolist()

    def at(i, w):
        def pre(module, args):
            if i in moments:
                raise ValueError("Repeated projection")
            x = detached(batch, args[0]).float()
            moments[i] = moment((x @ w.T).cpu().double(), lengths)

        return pre

    with ExitStack() as stack:
        for i, w in zip(SITES, weights, strict=True):
            stack.enter_context(
                layers[i].mlp.down_proj.register_forward_pre_hook(at(i, w))
            )
        yield
    if set(moments) != set(SITES):
        raise ValueError("Missing layer inputs")


@contextmanager
def substitute(engine, batch, plain, sorted_factors, phase):
    import torch

    if phase not in ("prompt", "response"):
        raise ValueError("Unknown segment")
    mask = torch.zeros_like(batch[0], dtype=torch.bool)
    mask[tuple(batch[1][:2])] = True
    if phase == "prompt":
        mask = ~mask

    def replace(full, subset):
        def hook(module, args, out):
            changes = [fit.down_lora.adapter(args[0], *pair) for pair in (subset, full)]
            return out + torch.where(mask[..., None], *changes)

        return hook

    layers = m.base.core.layers_of(engine)
    with ExitStack() as stack:
        for i, x, y in zip(SITES, plain, sorted_factors, strict=True):
            stack.enter_context(
                layers[i].mlp.down_proj.register_forward_hook(replace(x, y))
            )
        yield


def predictions(engine, batch):
    import torch.nn.functional as F

    body = m.base.core.backbone_of(engine)
    x = detached(batch, body(input_ids=batch[0], use_cache=False).last_hidden_state)
    top, losses = [], []
    for h, y in zip(x.split(128), batch[1][2].split(128), strict=True):
        z = engine.model.lm_head(h).float()
        top.extend(z.argmax(dim=1).tolist())
        losses.extend(F.cross_entropy(z, y, reduction="none").tolist())
    return top, losses


def observe(engine, data, plain, weights):
    moments = {}
    prediction = {}
    for k, batch in data.items():
        moments[k] = {}
        with (
            fit.attach(engine, SITES, plain),
            measurement(engine, batch, weights, moments[k]),
        ):
            prediction[k] = predictions(engine, batch)
    diffs = {i: contrast({k: ms[i] for k, ms in moments.items()}) for i in SITES}
    return diffs, prediction


def evaluate(engine, control, observed, groups, base, plain, folded):
    from statistics import mean

    summary = {}
    for kind, batch in groups.items():
        with (
            fit.attach(engine, SITES, folded)
            if control in (*ARMS, "plain")
            else substitute(engine, batch, plain, folded, control)
        ):
            now = predictions(engine, batch)
        if observed is not None and observed[kind] != now:
            raise ValueError("Reload changed logits")
        p, loss = base[kind]
        changes = sum(a != b for a, b in zip(now[0], p, strict=True))
        summary[kind] = [len(p), changes, mean(loss), mean(now[1])]
    return summary


def validate(data):
    files, sites, tests = data["files"], data["sites"], data["tests"]
    if (
        set(files) != set(ARMS)
        or len({item["sha256"] for item in files.values()}) != len(ARMS)
        or len({item["bytes"] for item in files.values()}) != 1
        or not 2 * PARAMETERS < files["sorted"]["bytes"] < 2 * PARAMETERS + 65536
        or [r["site"] for r in sites] != SITES
        or set(tests) != set(PROBES)
    ):
        raise ValueError("Incomplete rank study")
    for rec in sites:
        ratios = rec["share"]
        if (
            set(ratios) != set(ARMS)
            or not all(0 < v < 1.001 for v in ratios.values())
            or not 0 <= rec["error"] < 0.001
            or abs(math.sqrt(ratios["matched"] / ratios["sorted"]) - 1) > 0.001
        ):
            raise ValueError("Changed update norm")
        for key in ("fit", "check"):
            row = rec[key]
            if (
                set(row) != set(ARMS)
                or not all(-1.00001 < v < 1.00001 for v in row.values())
                or abs(row["sorted"] + row["opposite"]) > 1e-6
                or (key == "fit" and row["sorted"] + 1e-6 < max(row.values()))
            ):
                raise ValueError("Invalid response contrast")
    for groups in tests.values():
        if set(groups) != set(SKILLS):
            raise ValueError("Missing trials")
        for k, (n, flips, base, edited) in groups.items():
            if (
                not 0 <= flips <= n
                or n <= 0
                or (n, base) != (tests["plain"][k][0], tests["plain"][k][2])
                or not (0 <= base < math.inf and 0 <= edited < math.inf)
            ):
                raise ValueError("Incorrect response summary")


def checked():
    doc = read(DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Different source or result")
    validate(data)
    for arm, item in data["files"].items():
        if (
            checksum(path(arm)) != item["sha256"]
            or path(arm).stat().st_size != item["bytes"]
        ):
            raise ValueError("Mismatched weights")
    return data["files"]


def study(engine, gg, device="cuda"):
    import random

    rng = random.Random(SEED)
    plain = original(gg, device)
    matrices = [thin(*ab) for ab in plain]
    weights = [w.float().to(device) for _, w in matrices]
    train, test = [
        {
            k: m.nt.transfer.batch(b, engine.tok.pad_token_id, device)
            for k, b in group.items()
        }
        for group in samples()
    ]
    select, _ = observe(engine, train, plain, weights)
    all_axes = {}
    parts = {arm: [] for arm in ARMS}
    sites = []
    for i, (q, w) in zip(SITES, matrices, strict=True):
        axes = directions(w, select[i], rng.choices([-1, 1], k=2))
        all_axes[i] = axes
        split, share, err = compress(q, w, axes)
        for method, pair in split.items():
            parts[method].append(tuple(v.half().to(device) for v in pair))
        sites.append({"site": i, "share": share, "error": err})
    print("Selected retained modes at", len(sites), "sites", flush=True)
    check, full = observe(engine, test, plain, weights)
    for row in sites:
        i = row["site"]
        for key, vals in (("fit", select), ("check", check)):
            row[key] = {
                arm: float((v.T @ vals[i] @ v).trace())
                for arm, v in all_axes[i].items()
            }

    def baseline():
        return {k: predictions(engine, b) for k, b in test.items()}

    base = baseline()
    tests = {}
    files = {}
    for arm, factors in {"plain": plain, **parts}.items():
        with fit.attach(engine, SITES, factors):
            active = baseline()
        if active == base or (arm == "plain" and active != full):
            raise ValueError("Inactive edit or changed readout")
        if arm != "plain":
            factors = fit.down_lora.export(
                gg, path(arm), factors, layers=SITES, alpha=4
            )
            files[arm] = {
                "sha256": checksum(path(arm)),
                "bytes": path(arm).stat().st_size,
            }
        tests[arm] = evaluate(engine, arm, active, test, base, plain, factors)
        if baseline() != base:
            raise ValueError("Rollback failed")
        print("Verified", arm, flush=True)
    for phase in ("prompt", "response"):
        tests[phase] = evaluate(engine, phase, None, test, base, plain, parts["sorted"])
        if baseline() != base:
            raise ValueError("Rollback failed")
    return {"files": files, "sites": sites, "tests": tests}


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    src, _ = m.layer_trial.file_info(anchor.MODEL)
    gg = m.base.tensors.library()
    engine, _ = m.load_deployed(gg, m.base.decode(gg, src, cfg["model"]))
    fp = m.base.fingerprint(engine.model)
    with torch.no_grad():
        result = study(engine, gg)
    if (
        config() != cfg
        or fp != m.base.fingerprint(engine.model)
        or checksum(src) != cfg["model"]
    ):
        raise ValueError("Changed input")
    validate(result)
    write(DONE, {"config": cfg, "data": result, "digest": digest(result)})
    checked()
    print("Verified all rank edits")


if __name__ == "__main__":
    run()
