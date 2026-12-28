"""Compensate removed FFN channels by editing only existing Q3_K scales."""

import argparse
import math
import shutil

import trajectory_cut as t
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

b, core = t.b, t.core
RIDGE = 0.25
BOUND = 0.5
SAMPLES = 16
KINDS = ("block", "row", "shift")


def base(n):
    return t.keys(n)[1]


def keys(n):
    return [f"track-{n}-{name}" for name in KINDS]


def marker(n):
    return t.marker(n).with_name(f"scales-{n}.json")


def config(n):
    parent = t.checked(base(n))
    return {
        **t.spec(n),
        "cut": parent["sha256"],
        "plan": digest(parent["drop"]),
        "samples": SAMPLES,
        "ridge": RIDGE,
        "bound": BOUND,
        "scale_protocol": 1,
    }


def sample_points(ends, count=SAMPLES):
    """Use the last token in each equal-length interval, without padding."""
    import torch

    if ends.ndim != 1 or count < 1 or ends.min() < count - 1:
        raise ValueError("Insufficient context")
    idx = torch.arange(len(ends), device=ends.device)
    r = torch.arange(1, count + 1, device=ends.device)
    pos = ((ends[:, None] + 1) * r) // count - 1
    return idx.repeat_interleave(count), pos.flatten()


def gain_fit(parts, drop):
    """Fit the residual of deleted blocks at fixed, unmodified layer inputs."""
    import torch

    if (
        parts.ndim != 3
        or not 0 < len(drop) < len(parts) - 1
        or drop != sorted(set(drop))
        or drop[0] < 0
        or drop[-1] >= len(parts)
    ):
        raise ValueError("Invalid intervention")
    keep = [i for i in range(len(parts)) if i not in drop]
    missing = parts[drop].sum(0)
    # One independent regression for each output row, with a term for each block.
    x = parts[keep].permute(2, 1, 0).contiguous()
    y = missing.T.unsqueeze(-1)
    gram = x.transpose(1, 2).bmm(x).cpu()
    rhs = x.transpose(1, 2).bmm(y).cpu()
    if not torch.isfinite(gram).all() or not torch.isfinite(rhs).all():
        raise ValueError("Nonfinite contributions")
    diag = gram.diagonal(dim1=-2, dim2=-1)
    diag.add_(
        RIDGE * torch.maximum(diag, 0.01 * diag.mean(1, keepdim=True)).clamp_min(1e-10)
    )
    delta = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).squeeze(-1)
    delta = delta.clamp(-BOUND, BOUND)
    scalar = rhs.sum(1) / gram.sum((1, 2))[:, None]
    return {
        "block": 1 + delta,
        "row": 1 + scalar.clamp(-BOUND, BOUND).expand_as(delta),
        "shift": 1 + delta.roll(len(keep) // 2, 1),
    }


def fit(engine, batch, drops):
    x, points = batch
    if len(x) != 136 or len(points[0]) != 200:
        raise ValueError("Wrong calibration")
    pos = sample_points(points[1][-len(x) :])
    gains = {name: [] for name in KINDS}
    handles = []

    def hook(module, args):
        i = len(gains["block"])
        parts = t.contributions(args[0][pos], module.weight, b.BLOCK)
        for k, value in gain_fit(parts, drops[i]).items():
            gains[k].append(value)
        if i % 5 == 0:
            print("Scale fit", i, flush=True)

    try:
        for layer in core.layers_of(engine):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook))
        core.backbone_of(engine)(input_ids=x, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    if any(len(v) != len(drops) for v in gains.values()):
        raise ValueError("Incomplete fit")
    return gains


def replace_scales(data, gain):
    import numpy as np

    if (
        data.dtype != np.uint8
        or data.size != gain.size * b.f.BLOCK_BYTES
        or gain.ndim != 2
        or not np.isfinite(gain).all()
        or np.any(abs(gain - 1) > BOUND + 1e-6)
    ):
        raise ValueError("Invalid packed adjustment")
    out = np.array(data, copy=True, order="C")
    # hmask[32], qs[64], scales[12], d[2] per 256 input channels.
    block = out.reshape(*gain.shape, 110)
    d = block[:, :, 108:].view("<f2")[:, :, 0]
    d[:] = (d.astype(np.float32) * gain).astype("<f2")
    if not np.isfinite(d).all():
        raise ValueError("Scale overflow")
    return out


def export(g, source, key, gains, cfg, *, only=None):
    import numpy as np

    path = t.path(key)
    tmp = path.with_suffix(".partial")
    parent = g.GGUFReader(str(source))
    if only is not None and only not in range(b.f.N):
        raise ValueError("Unknown output projection")
    layers = range(b.f.N) if only is None else (only,)
    targets = {b.f.o.names(i)[-1]: i for i in layers}
    if len(gains) != b.f.N:
        raise ValueError("Missing layers")
    shutil.copyfile(source, tmp)
    with tmp.open("r+b") as writer:
        for v in parent.tensors:
            if v.name in targets:
                gain = gains[targets[v.name]].numpy()
                if int(v.tensor_type) != b.f.Q3 or gain.shape != (
                    b.f.HIDDEN,
                    cfg["width"] // b.BLOCK,
                ):
                    raise ValueError("Unexpected tensor")
                writer.seek(v.data_offset)
                writer.write(replace_scales(v.data, gain))
    reloaded = g.GGUFReader(str(tmp))
    if (
        tmp.stat().st_size != cfg["bytes"]
        or sum(int(v.n_elements) for v in reloaded.tensors) != cfg["parameters"]
        or bytes(reloaded.data[: reloaded.data_offset])
        != bytes(parent.data[: parent.data_offset])
    ):
        raise ValueError("Changed size or directory")
    counts = []
    for orig, saved in zip(parent.tensors, reloaded.tensors, strict=True):
        if orig.name != saved.name or orig.data_offset != saved.data_offset:
            raise ValueError("Tensor layout changed")
        if orig.name not in targets:
            if not np.array_equal(orig.data, saved.data):
                raise ValueError("Unrelated tensor changed")
            continue
        a, c = (v.data.reshape(-1, 110) for v in (orig, saved))
        if not np.array_equal(a[:, :108], c[:, :108]):
            raise ValueError("Changed quantization codes")
        u, v = (z[:, 108:].view("<f2").reshape(-1) for z in (a, c))
        expected = (u.astype("f4") * gains[targets[orig.name]].numpy().ravel()).astype(
            "<f2"
        )
        if not np.array_equal(v, expected):
            raise ValueError("Scale readback mismatch")
        counts.append(int((v != u).sum()))
    if len(counts) != len(targets) or not all(counts):
        raise ValueError("Missing edit")
    sha = checksum(tmp)
    if path.exists() and checksum(path) != sha:
        raise ValueError("Different previous file")
    tmp.replace(path)
    return sha, counts


def hold(engine, payload):
    """Freeze the intact input to each down projection on distinct problems."""
    ids, points, _ = payload
    pos = sample_points(points[1][len(ids) :])
    return capture(engine, ids, pos)


def capture(engine, ids, pos):
    captured = []
    handles = []

    def hook(module, args):
        captured.append(args[0][pos])

    try:
        for layer in core.layers_of(engine):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook))
        core.backbone_of(engine)(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    if len(captured) != b.f.N:
        raise ValueError("Wrong reference width")
    return captured


def local_error(x, full, reduced, drop, block=b.BLOCK):
    import torch

    cols = torch.arange(x.shape[1], device=x.device).reshape(-1, block)
    keep = [i for i in range(len(cols)) if i not in drop]
    y = x.float() @ full.float().T
    observed = x.index_select(1, cols[keep].flatten()).float() @ reduced.float().T
    return [float((y - observed).square().sum()), float(y.square().sum())]


def measure(engine, g, path, drops, x, held, intact):
    import torch

    import bit_tensors
    import paired_stream as p

    book = {v.name: v for v in g.GGUFReader(str(path)).tensors}
    with t.rollback(engine) as original:
        errors = []
        for i, layer in enumerate(core.layers_of(engine)):
            mats = [bit_tensors.decode(book[k], "cuda") for k in b.f.o.names(i)]
            expected = t.gather(original[i], drops[i], b.BLOCK)
            if any(not torch.equal(mats[j], expected[j]) for j in (0, 1)):
                raise ValueError("Wrong gate or up projection")
            errors.append(local_error(x[i], original[i][2], mats[2], drops[i]))
            core.assign(layer, mats)
        tests, paired = t.probe(engine, held, intact)
    if not torch.equal(p.run_layers(engine, held["direct"])[1], intact["direct"][1]):
        raise ValueError("Intact rollback failure")
    return {"local": errors, "tests": tests, "paired": paired}


def run(n):
    import torch

    import card_focus
    import paired_stream as p
    import stream_balance as bal

    torch.set_num_threads(2)
    cfg = config(n)
    src = t.path(base(n))
    prior = t.checked(base(n))
    drops = prior["drop"]
    if checksum(src) != cfg["cut"] or checksum(b.o.path(b.SOURCE)) != cfg["parent"]:
        raise ValueError("Source changed")
    results = {}
    with torch.no_grad(), card_focus.deployed(b.SOURCE) as (engine, g):
        held = {
            "checked": p.encode(engine)["checked"],
            "direct": bal.direct(engine.tok, "cuda"),
        }
        intact = {k: p.run_layers(engine, v)[:2] for k, v in held.items()}
        x = hold(engine, held["checked"])
        before = measure(engine, g, src, drops, x, held, intact)
        if any(before[f] != prior[f] for f in ("tests", "paired")):
            raise ValueError("Changed cut response")
        results[base(n)] = {**before, "sha256": cfg["cut"], "counts": [0] * b.f.N}
        gains = fit(engine, t.calibration(engine.tok, "cuda"), drops)
        for k, kind in zip(keys(n), KINDS, strict=True):
            sha, counts = export(g, src, k, gains[kind], cfg)
            result = measure(engine, g, t.path(k), drops, x, held, intact)
            if checksum(t.path(k)) != sha:
                raise ValueError("Changed model after reload")
            results[k] = {**result, "counts": counts, "sha256": sha}
            print(k, sum(counts), result["tests"], flush=True)
    if checksum(src) != cfg["cut"] or cfg != config(n):
        raise ValueError("Source changed during run")
    validate(n, cfg, results)
    write(marker(n), {"config": cfg, "results": results, "digest": digest(results)})
    checked(keys(n)[0])


def validate(n, cfg, results, *, variants=None):
    variants = keys(n) if variants is None else variants
    if (
        set(results) != {base(n), *variants}
        or len({v["sha256"] for v in results.values()}) != len(results)
        or results[base(n)]["sha256"] != cfg["cut"]
    ):
        raise ValueError("Wrong files")
    ref = results[base(n)]
    for k, v in results.items():
        if (
            t.path(k).stat().st_size != cfg["bytes"]
            or len(v["counts"]) != b.f.N
            or any(
                not 0 <= count <= n * b.f.HIDDEN or (count == 0) != (k == base(n))
                for count in v["counts"]
            )
            or len(v["local"]) != b.f.N
            or not all(
                0 < r < math.inf and e == s[1] and 0 < e < math.inf
                for (r, e), s in zip(v["local"], ref["local"], strict=True)
            )
        ):
            raise ValueError("Invalid packed measurements")
        for name, size in (("checked", 32), ("direct", 64)):
            shared, change, margin, correct, both = v["tests"][name]
            losses, energies = v["paired"][name]
            if (
                not 0 < shared < math.inf
                or not math.isfinite(margin)
                or not 0 <= both <= size
                or not 2 * both <= correct <= size + both
                or len(losses) != size
                or energies != ref["paired"][name][1]
                or len(energies) != size
                or min(losses) < 0
                or min(energies) <= 0
                or not math.isclose(
                    change, math.sqrt(sum(losses) / sum(energies)), rel_tol=1e-5
                )
            ):
                raise ValueError("Invalid downstream probe")


def checked(k):
    n, kind = t.role(k)
    if kind not in KINDS:
        raise ValueError("Not a scale repair")
    doc = read(marker(n))
    cfg = config(n)
    if doc["config"] != cfg or digest(doc["results"]) != doc["digest"]:
        raise ValueError("Stale scale trial")
    validate(n, cfg, doc["results"])
    return {**cfg, **doc["results"][k]}


def job(n):
    from campaign import Work

    return Work(
        f"packed-gain-{n}",
        marker(n),
        ("./torch-run", "packed_gain.py", str(n)),
        (t.marker(n),),
    )


def report():
    import gate_trial as gate
    import layer_reserve as z
    import work_repeat as r

    rows = []
    deployments = []
    comparisons = []
    for n in t.WIDTHS:
        if not marker(n).exists():
            continue
        cfg = checked(keys(n)[0])
        data = read(marker(n))["results"]
        prior = data[base(n)]["local"]
        for k, entry in data.items():
            errors = entry["local"]
            rms = math.sqrt(sum(v[0] for v in errors) / sum(v[0] for v in prior))
            better = sum(a[0] < b[0] for a, b in zip(errors, prior, strict=True))
            tests = entry["tests"]
            for target in keys(n)[:2]:
                if k == target:
                    continue
                for panel, title in (("checked", "Work"), ("direct", "Direct")):
                    reference = entry["paired"][panel]
                    count, effect, lower, upper = t.contrast(
                        reference, data[target]["paired"][panel]
                    )
                    comparisons.append(
                        row(
                            t.FILES[target],
                            title,
                            t.FILES[k],
                            f"{count}/{len(reference[0])}",
                            f"{effect:+.4f}",
                            f"{lower:+.4f} to {upper:+.4f}",
                        )
                    )
            rows.append(
                row(
                    t.FILES[k],
                    f"{cfg['bytes']:,}",
                    f"{sum(entry['counts']):,}",
                    f"{100 * rms:.2f}%",
                    better,
                    *[f"{tests[s][1]:.4f}" for s in ("checked", "direct")],
                    tests["checked"][-1],
                    tests["direct"][-1],
                )
            )
            a = z.checked(k) if z.marker(k).exists() else None
            d = r.checked(k) if r.marker(k).exists() else None
            tools = (
                gate.checked(k, "direct")[0]
                if gate.marker(k, "direct").exists()
                else None
            )
            if a or d or tools:
                deployments.append(
                    row(
                        t.FILES[k],
                        *(
                            [len(a[0] & z.checked("teacher")[0]), len(a[1])]
                            if a
                            else ["–", "–"]
                        ),
                        *(
                            [
                                len(d["pairs"] & r.checked("teacher")["pairs"]),
                                len(d["wins"]),
                            ]
                            if d
                            else ["–", "–"]
                        ),
                        *(
                            [len(tools["minimal"]), len(tools["reading"])]
                            if tools
                            else ["–", "–"]
                        ),
                        f"{a[4]:,.1f}" if a else "–",
                        f"{a[3]:.1f}" if a else "–",
                    )
                )
    title = "### Can existing quantization scales carry the correction?"
    intro = "The [scale experiment](ACTIVATIONS.md#can-existing-quantization-scales-carry-the-correction) keeps the same surviving channels and quantization codes. Only existing FP16 scale fields in down projections can change. Local error compares layer outputs on the same intact inputs, relative to the original cut. Improved counts layers with lower local error out of 26. Work and Direct show the end-to-end error in responding to a changed premise divided by the intact response norm. Lower is better for all three errors."
    if not rows:
        return [
            title,
            "",
            intro,
            "",
            "No file has passed all export and replay checks yet.",
            "",
        ]
    lines = [
        title,
        "",
        intro,
        "",
        "The final two columns require both first differing answer tokens to be correct. Checked supplies a verified calculation and Direct omits it. Both supply any answer prefix shared by the pair. These are separate from complete generated answers.",
        "",
        "| File | Bytes | Scales edited | Local error | Improved | Work | Direct | Checked /32 | Direct /64 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Reduction is the reference error minus the fitted error. Positive values favor the fit. Intervals resample whole pairs within skill and difficulty 2,000 times. Row comparisons against local and shifted scales are exploratory at 2.69B. We recorded the follow-up prediction before the 2.08B trial.",
        "",
        "| Fit | Panel | Reference | Pairs improved | Reduction | Descriptive 95% interval |",
        "|---|---|---|---:|---:|---:|",
        *comparisons,
        "",
    ]
    if deployments:
        lines += [
            "The two reasoning panels count complete pairs also solved by the teacher. Games require an exact final order. Independent tool tasks and reading controls allow 24 tokens per turn. GPU buffers and batched seconds cover the main reasoning and game run. A dash marks a pending result.",
            "",
            "| File | Teacher pairs /95 | Games /24 | Repeat /48 | Games /12 | Tools /120 | Read /24 | GPU MiB | Seconds |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *deployments,
            "",
            *t.retention(scales=True),
        ]
    return lines


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("n", type=int, choices=t.WIDTHS)
    run(cli.parse_args().n)
