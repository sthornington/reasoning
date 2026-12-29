"""Fit one gain per surviving MLP channel and fold it into the Q4_K up rows."""

import math
import shutil
from contextlib import ExitStack

import channel_contrast as contrast
import channel_joint as j
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

m, x, t, pg = j.m, j.x, j.t, j.d.r.pg
PLAIN, PAIRED, ROTATE = m.AMPLITUDE
BASE = j.JOINT
SITES = (4, 7, 17, 25)
RIDGE, BOUND = 0.25, 0.5
DONE = j.ROOT / "amplitude.json"


def config():
    prior = j.checked()
    base = prior["files"][BASE]
    cfg = {
        **j.config(),
        "amplitude": 1,
        "cut": base["sha256"],
        "channels": digest(base["indices"]),
        "sites": list(SITES),
        "ridge": RIDGE,
        "bound": BOUND,
        "arms": list(m.AMPLITUDE),
    }
    return cfg, prior


def solve(groups, w):
    """Fit residuals by channel without materializing position x channel x output."""
    import torch

    if len(groups) not in (1, 4) or w.ndim != 2:
        raise ValueError("Missing channel groups")
    n = w.shape[1]
    gram = w.new_zeros(n, n)
    rhs = w.new_zeros(n)
    for i, (a, residual) in enumerate(groups):
        if a.ndim != 2 or a.shape[1] != n or residual.shape != (len(a), w.shape[0]):
            raise ValueError("Incompatible target")
        energy = residual.square().sum()
        if not 0 < float(energy) < math.inf:
            raise ValueError("No reference error")
        weight = (1 if i == 0 else 1 / 3) / energy
        gram.add_((a.T @ a) * weight)
        rhs.add_((a * (residual @ w)).sum(0) * weight)
    gram.mul_(w.T @ w)
    gram = (gram + gram.T) * 0.5
    diag = gram.diagonal()
    if (
        not torch.isfinite(gram).all()
        or not torch.isfinite(rhs).all()
        or not diag.mean() > 0
    ):
        raise ValueError("Invalid channel regression")
    diag.add_(RIDGE * torch.maximum(diag, 0.01 * diag.mean()))
    delta = torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(gram)).flatten()
    if not torch.isfinite(delta).all():
        raise ValueError("Invalid channel coefficient")
    return 1 + delta.clamp(-BOUND, BOUND)


def groups(activations, residual, rotated):
    def split(a):
        return contrast.groups(a[:-64], a[-64:], rotated)

    return list(zip(split(activations), split(residual), strict=True))


def fit(engine, keep, wide, cut):
    import torch

    ids, points = t.calibration(engine.tok, "cuda")
    captured = pg.capture(engine, ids, contrast.positions(points, timing=False))
    gains, stats = ({k: [] for k in m.AMPLITUDE} for _ in range(2))
    for i, (a, subset, original, packed) in enumerate(
        zip(captured, keep, wide, cut, strict=True)
    ):
        if not all(
            torch.equal(new, old.index_select(0, subset))
            for new, old in zip(packed[:2], original[:2], strict=True)
        ):
            raise ValueError("Unknown order or edited input rows")
        w = packed[2].float()
        a = a.float()
        retained = a.index_select(1, subset)
        missing = a @ original[2].float().T - retained @ w.T
        paired = groups(retained, missing, False)
        for k, rows in (
            (PLAIN, paired[:1]),
            (PAIRED, paired),
            (ROTATE, groups(retained, missing, True)),
        ):
            value = solve(rows, w)
            errors = [
                float((r - (z * (value - 1)) @ w.T).square().sum() / r.square().sum())
                for z, r in paired
            ]
            stats[k].append(
                {
                    "mean": float(value.mean()),
                    "rms": float((value - 1).square().mean().sqrt()),
                    "clipped": int(((value - 1).abs() == BOUND).sum()),
                    "errors": errors,
                }
            )
            gains[k].append(value.cpu())
        print("Calibrated", i, flush=True)
    return {k: torch.stack(v) for k, v in gains.items()}, stats


def scaled(data, gain, hidden):
    """Scale both d and dmin of each Q4_K block. Never change its 4-bit codes."""
    import numpy as np

    if (
        data.dtype != np.uint8
        or gain.ndim != 1
        or not len(gain)
        or hidden <= 0
        or hidden % 256
        or data.size != len(gain) * (hidden // 256) * 144
        or not np.isfinite(gain).all()
        or (abs(gain - 1) > BOUND).any()
    ):
        raise ValueError("Invalid Q4_K tensor or factor")
    out = data.copy()
    fields = out.reshape(len(gain), -1, 144)[:, :, :4].view("<f2")
    fields[:] = fields.astype("f4") * gain[:, None, None]
    if not np.isfinite(fields).all():
        raise ValueError("Nonfinite packed gain")
    return out


def verify_codes(old, new, gain, hidden):
    import numpy as np

    if (
        old.shape != new.shape
        or new.dtype != np.uint8
        or not np.array_equal(scaled(old, gain, hidden), new)
    ):
        raise ValueError("Altered scale or code")
    a, b = [v.reshape(len(gain), -1, 144) for v in (old, new)]
    if not np.array_equal(a[:, :, 4:], b[:, :, 4:]):
        raise ValueError("Changed Q4_K code")
    return int(np.count_nonzero(a[:, :, :4].view("<u2") != b[:, :, :4].view("<u2")))


def export(gg, cfg, k, gains):
    import numpy as np

    src, dest = m.path(BASE), m.path(k)
    tmp = dest.with_suffix(".partial")
    book = gg.GGUFReader(str(src))
    if k not in m.AMPLITUDE or gains.shape != (m.COUNT, j.WIDTH):
        raise ValueError("Changed amplitude layout")
    factors = {m.f.o.names(i)[1]: g.numpy() for i, g in enumerate(gains)}
    shutil.copyfile(src, tmp)
    with tmp.open("r+b") as output:
        for v in book.tensors:
            if v.name in factors:
                if v.tensor_type.name != "Q4_K" or tuple(v.shape[:2]) != (
                    m.f.HIDDEN,
                    j.WIDTH,
                ):
                    raise ValueError("Unexpected up row format")
                replacement = scaled(v.data, factors[v.name], m.f.HIDDEN)
                output.seek(v.data_offset)
                if (
                    output.write(memoryview(replacement).cast("B"))
                    != replacement.nbytes
                ):
                    raise ValueError("Short write")
    saved = gg.GGUFReader(str(tmp))
    if (
        tmp.stat().st_size != cfg["bytes"]
        or sum(int(v.n_elements) for v in saved.tensors) != cfg["parameters"]
        or bytes(saved.data[: saved.data_offset])
        != bytes(book.data[: book.data_offset])
    ):
        raise ValueError("Invalid deployment")
    changed = {}
    for a, b in zip(book.tensors, saved.tensors, strict=True):
        if a.name != b.name or a.data_offset != b.data_offset:
            raise ValueError("Layout mismatch")
        if a.name in factors:
            changed[a.name] = verify_codes(a.data, b.data, factors[a.name], m.f.HIDDEN)
        elif not np.array_equal(a.data, b.data):
            raise ValueError("Changed unrelated bytes")
    if changed.keys() != factors.keys() or min(changed.values()) <= 0:
        raise ValueError("Incomplete amplitude edit")
    sha = m.checksum(tmp)
    tmp.replace(dest)
    return {
        "sha256": sha,
        "bytes": dest.stat().st_size,
        "parameters": cfg["parameters"],
        "widths": [j.WIDTH] * m.COUNT,
        "fields": sum(changed.values()),
    }


def intervention(body, batch, gains):
    """Intervene on actual survivor activations before the down matrix."""

    def hook(factor):
        def scale(layer, args):
            (a,) = args
            return ((a.float() * factor).to(a.dtype),)

        return scale

    with ExitStack() as stack:
        for layer, factor in zip(body.layers, gains, strict=True):
            handle = layer.mlp.down_proj.register_forward_pre_hook(hook(factor))
            stack.callback(handle.remove)
        return x.forward(body, batch)


def evaluate(engine, gg, batch, intact, baseline, gains, files):
    import torch

    body = t.core.backbone_of(engine)
    target = x.differences(intact)
    start = x.forward(body, batch)

    def rollback():
        if not torch.equal(start, x.forward(body, batch)):
            raise ValueError("Changed untreated cut")

    for k, entry in files.items():
        ideal = intervention(body, batch, gains[k].to(start.device))
        entry["activation"] = x.losses(ideal, target)
        rollback()
        weights = m.decode(gg, k)
        effects = {}
        for site in SITES:
            with t.rollback(engine):
                t.core.assign(body.layers[site], weights[site])
                effects[str(site)] = x.losses(x.forward(body, batch), target)
            rollback()
        entry["sites"] = effects
        with t.rollback(engine):
            t.core.restore(engine, weights)
            edited = x.forward(body, batch)
            entry["losses"] = x.losses(edited, target)
            entry["rounding"] = x.losses(edited, x.differences(ideal))
        rollback()
        print("Checked", k, sum(entry["losses"]), flush=True)
    if not torch.equal(start, baseline):
        raise ValueError("Different recipient")


def experiment(engine, gg, cfg, prior):
    import torch

    body = t.core.backbone_of(engine)
    wide = t.core.remember(engine)
    cut = m.decode(gg, BASE)
    info = prior["files"][BASE]
    keep = torch.tensor(info["indices"], device="cuda")
    gains, stats = fit(engine, keep, wide, cut)
    files = {}
    for k, values in gains.items():
        files[k] = {**export(gg, cfg, k, values), "layers": stats[k]}
    # Only the independent diagnostic and deployed trials use held-out cases.
    batch = x.panels(engine.tok, "cuda")["repeat"]
    intact = x.forward(body, batch)
    energy = x.differences(intact).square().sum(1).tolist()
    with t.rollback(engine):
        t.core.restore(engine, cut)
        baseline = x.forward(body, batch)
        losses = x.losses(baseline, x.differences(intact))
        if energy != prior["energy"] or losses != info["losses"]:
            raise ValueError("Different intact or cut baseline")
        evaluate(engine, gg, batch, intact, baseline, gains, files)
    if not torch.equal(intact, x.forward(body, batch)):
        raise ValueError("Changed intact file")
    return {"energy": energy, "cut": losses, "files": files}


def validate(cfg, data, prior):
    if (
        data["energy"] != prior["energy"]
        or data["cut"] != prior["files"][BASE]["losses"]
        or len(data["energy"]) != 32
        or set(data["files"]) != set(m.AMPLITUDE)
    ):
        raise ValueError("Changed control panel")
    seen = {cfg["cut"]}
    for k, v in data["files"].items():
        if (
            v["sha256"] in seen
            or len(v["sha256"]) != 64
            or v["bytes"] != cfg["bytes"]
            or v["parameters"] != cfg["parameters"]
            or v["widths"] != [cfg["width"]] * m.COUNT
            or not 0 < v["fields"] <= 2 * m.COUNT * cfg["width"] * (m.f.HIDDEN // 256)
            or len(v["layers"]) != m.COUNT
            or set(v["sites"]) != set(map(str, SITES))
            or m.path(k).stat().st_size != v["bytes"]
        ):
            raise ValueError("Invalid channel-gain deployment")
        seen.add(v["sha256"])
        for layer in v["layers"]:
            if (
                not 1 - BOUND <= layer["mean"] <= 1 + BOUND
                or not 0 <= layer["rms"] <= BOUND
                or not 0 <= layer["clipped"] <= cfg["width"]
                or len(layer["errors"]) != 4
                or not all(0 <= z < math.inf for z in layer["errors"])
            ):
                raise ValueError("Invalid local intervention")
        for scores in (
            v["losses"],
            v["activation"],
            v["rounding"],
            *v["sites"].values(),
        ):
            x.error(data, scores)


def checked():
    cfg, prior = config()
    doc = read(DONE)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed scale intervention")
    validate(cfg, doc["data"], prior)
    return doc["data"]


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg, prior = config()

    def verify():
        if (
            m.checksum(j.b.o.path(j.b.SOURCE)) != cfg["parent"]
            or m.checksum(m.path(BASE)) != cfg["cut"]
        ):
            raise ValueError("Source changed")

    verify()
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg, cfg, prior)
    verify()
    if config()[0] != cfg or any(
        m.checksum(m.path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("File changed")
    validate(cfg, data, prior)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def job():
    from campaign import Work

    return Work(
        "channel-amplitude", DONE, ("./torch-run", "channel_amplitude.py"), (j.DONE,)
    )


def report():
    from statistics import mean

    if not DONE.exists():
        return []
    data = checked()
    rows = []
    local = []
    for k, v in data["files"].items():
        values = [
            v["activation"],
            v["losses"],
            v["rounding"],
            *(v["sites"][str(i)] for i in SITES),
        ]
        rows.append(row(m.ALL[k], *(f"{x.error(data, q):.4f}" for q in values)))
        local.append(
            row(
                m.ALL[k],
                f"{v['parameters']:,}",
                f"{v['bytes']:,}",
                f"{v['fields']:,}",
                f"{mean(q['rms'] for q in v['layers']):.2%}",
                *(f"{mean(q['errors'][i] for q in v['layers']):.3%}" for i in range(4)),
            )
        )
    return [
        "### Can we restore a channel’s contribution at the same size?",
        "",
        "The [gain experiment](ACTIVATIONS.md#can-each-surviving-channel-restore-part-of-the-deleted-signal) changes existing FP16 coefficients in the 2.39B joint cut. Fields counts coefficients changed. RMS averages the per-layer root mean square adjustment. The last four columns show mean local squared error relative to the untreated cut on calibration positions and three kinds of matched change. The controls use the same comparison even when fitted on other contrasts.",
        "",
        "| File | Parameters | Bytes | Fields | RMS | Distributed | Question | Answer | Tool |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *local,
        "",
        f"On 32 separate premise pairs, final response error for the untreated cut is {x.error(data, data['cut']):.4f}. Activation applies ideal gains before each down projection. File uses all reloaded weights. Difference measures disagreement between the two interventions relative to the intact response. The numbered columns change just that layer and compare to the intact response. Lower is closer. [Standalone answers](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) measure the remaining reasoning gap.",
        "",
        "| File | Activation | File error | Difference | Layer 4 | Layer 7 | Layer 17 | Layer 25 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run()
