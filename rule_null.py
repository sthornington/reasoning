"""Remove the response of a frozen calculation adapter on tool activations."""

import math

import rule_blend as b
import rule_work as work
import transfer
from inquiry import write
from skills_probe import digest
from width_study import read

m, p, r, f = b.m, b.p, b.r, b.f
PARENT = work.VALID
FULL, MIRROR, HALF, SMALL_MIRROR = r.NULL
RANKS = {FULL: 8, MIRROR: 8, HALF: 4, SMALL_MIRROR: 4}
CONTROLS = {FULL: MIRROR, HALF: SMALL_MIRROR}
DONE = f.marker(FULL)
CUTOFF = 1e-6


def config():
    source = f.checked(PARENT)
    return {
        "version": 1,
        "source": source["source"],
        "parent": source["sha256"],
        "layers": source["layers"],
        "ranks": RANKS,
        "cutoff": CUTOFF,
        "catalogs": list(p.web.TOKENS),
        "targets": m.SAMPLES,
        "batch": p.BATCH,
        "replication": r.TOKENS["replication"],
        "suffixes": list(b.cc.SUFFIXES),
    }


def inputs(engine, body, sites):
    import torch

    examples = m.examples(engine.tok)
    states = {i: [] for i in sites}
    for j in range(0, len(examples), p.BATCH):
        chunk = examples[j : j + p.BATCH]
        ids, (rows, pos, _) = transfer.batch(chunk, engine.tok.pad_token_id, "cuda")
        _, features = b.capture(body, sites, (ids, (rows, pos)))
        for i in sites:
            states[i].append(features[i].cpu().double())
    count = sum(len(y) for _, y in examples)
    if len(examples) != 48 or any(sum(map(len, v)) != count for v in states.values()):
        raise ValueError("Missing tool decision positions")
    return {k: torch.cat(v) for k, v in states.items()}


def operator_parts(pair):
    import torch

    # Factor the large product through a small matrix to check its spectrum.
    a, c = pair
    return torch.linalg.svdvals(
        torch.linalg.qr(c.double()).R @ torch.linalg.qr(a.double().T).R.T
    )


def response(x, pair):
    a, c = pair
    return (x @ a.double().T) @ c.double().T


def project(pair, x):
    import torch

    pair = tuple(t.detach().cpu() for t in pair)
    q, w = p.basis(pair)
    if (
        x.ndim != 2
        or x.shape[1] != w.shape[1]
        or not len(x)
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Invalid tool states")
    x = x.detach().cpu().double()
    _, sigma, vt = torch.linalg.svd(x, full_matrices=False)
    basis = vt[sigma > CUTOFF * sigma[0]]
    if not len(basis):
        raise ValueError("Null calibration states")
    revised = w - (w @ basis.T) @ basis
    u, s, v = torch.linalg.svd(revised, full_matrices=False)
    if not s[-1] > s[0] * 1e-10:
        raise ValueError("Insufficient rank outside tool space")
    original = torch.linalg.qr(w.T).Q
    denominator = (x @ w.T).square().sum()
    if not denominator > 0:
        raise ValueError("No calculation update on these inputs")
    files, stats = {}, {}
    for k, control in CONTROLS.items():
        n = RANKS[k]
        scale = s[:n].sqrt()
        a = scale[:, None] * v[:n]
        c = (q @ u[:, :n]) * scale
        reflected = 2 * (a @ original) @ original.T - a
        for name, inp in ((k, a), (control, reflected)):
            values = (inp, c)
            if not torch.allclose(
                operator_parts(values), s[:n], atol=1e-10, rtol=1e-10
            ):
                raise ValueError("Changed spectrum")
            # Use the exported row-major layout for both GPU replay paths.
            files[name] = tuple(t.half().contiguous() for t in values)
            stats[name] = {
                "positions": len(x),
                "dimension": len(basis),
                "distance": p.split.reconstruction(pair, [values]) ** 2,
                "rounded": p.split.reconstruction(pair, [files[name]]) ** 2,
                "response": float(
                    response(x, files[name]).square().sum() / denominator
                ),
                "spectrum": float(
                    (operator_parts(files[name]) - s[:n]).norm() / s[:n].norm()
                ),
            }
    verify(stats)
    return files, stats


def verify(values):
    if set(values) != set(RANKS):
        raise ValueError("Missing control")
    ref = values[FULL]
    for v in values.values():
        if not (
            0 < v["dimension"] <= v["positions"]
            and v["dimension"] == ref["dimension"]
            and v["positions"] == ref["positions"]
            and 0 <= v["response"] < math.inf
            and 0 < v["distance"] <= 1 + 1e-10
            and abs(v["rounded"] - v["distance"]) < 0.001
            and 0 <= v["spectrum"] < 0.002
        ):
            raise ValueError("Invalid projected adapter")
    for k, control in CONTROLS.items():
        x, y = values[k], values[control]
        if not (
            abs(x["distance"] - y["distance"]) < 1e-10
            and abs(x["rounded"] - y["rounded"]) < 0.001
            and x["response"] < 0.001
        ):
            raise ValueError("Unmatched removal or unresolved calibration response")


def residuals(x, parent, files):
    x = x.detach().cpu().double()
    original = response(x, parent)
    scale = original.square().sum()
    if not scale > 0:
        raise ValueError("Inactive parent")
    result = {}
    for name, pair in files.items():
        output = response(x, pair)
        result[name] = [
            float(output.square().sum() / scale),
            float((output - original).square().sum() / scale),
        ]
    return result


def trial(engine, gg, body, cfg):
    sites = cfg["layers"]
    batches = p.web.batches(engine.tok, "cuda")
    parent = p.split.load(gg, PARENT, f.checked(PARENT), "cuda")
    base = [b.s.x.forward(body, batch) for batch in batches]
    calibration = inputs(engine, body, sites)
    params = {k: [] for k in RANKS}
    layers = []
    for site, pair in zip(sites, parent, strict=True):
        files, stats = project(pair, calibration.pop(site))
        layers.append({"site": site, "predicted": stats})
        for k, values in files.items():
            params[k].append(tuple(v.cuda() for v in values))
        print("Projected", site, stats[FULL]["dimension"], flush=True)
    # Compare the original SVD layout with the row-major export layout on an
    # identical selection batch. Only the verified row-major run is scored.
    import torch

    contiguous = params[HALF]
    strided = [(a.T.contiguous().T, c) for a, c in contiguous]
    with f.install(body, sites, strided):
        first = b.s.x.forward(body, batches[0])
    with f.install(body, sites, contiguous):
        second = b.s.x.forward(body, batches[0])
    if not torch.equal(base[0], b.s.x.forward(body, batches[0])):
        raise ValueError("Layout check failed rollback")
    print(
        "Rank four differing hidden values by layout",
        int((first != second).sum()),
        flush=True,
    )
    data = p.measure(
        engine, gg, body, sites, batches, base, parent, params, layers, ranks=RANKS
    )
    batch, _ = b.probes(engine.tok, "cuda")
    _, states = b.capture(body, sites, batch)
    for i, site in enumerate(sites):
        old = tuple(t.cpu() for t in parent[i])
        files = {k: tuple(t.cpu() for t in v[i]) for k, v in params.items()}
        for name, x in zip(
            ("web", "argument", "rules"), states[site].split([48, 48, 96]), strict=True
        ):
            layers[i][name] = residuals(x, old, files)
    return data


def validate(cfg, data):
    p.validate(cfg, data, methods=RANKS, verify=verify, ranks=RANKS)
    for layer in data["layers"]:
        for label in ("web", "argument", "rules"):
            values = layer[label]
            if set(values) != set(RANKS) or any(
                len(v) != 2 or not all(math.isfinite(x) and x >= 0 for x in v)
                for v in values.values()
            ):
                raise ValueError("Missing held-out responses")


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed input projection")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "rule-null",
        DONE,
        ("./torch-run", "rule_null.py"),
        (f.marker(PARENT), r.marker("teacher", "train"), r.INPUTS),
    )


def report():
    if not DONE.exists():
        return []
    from followups import row

    d = checked()
    rows, costs = [], []
    for key, label in r.NULL.items():
        file = d["files"][key]
        panel = d["panels"]["independent"][key]["all"]["start"]
        costs.append(
            row(
                label,
                file["rank"],
                f"{file['adapter_parameters']:,}",
                f"{file['bytes']:,}",
                sum(panel[::2]),
                sum(panel[1::2]),
            )
        )
        for layer in d["layers"]:
            z = layer["predicted"][key]
            rows.append(
                row(
                    label,
                    layer["site"],
                    z["dimension"],
                    z["positions"],
                    f"{z['rounded']:.3%}",
                    f"{z['response']:.3%}",
                    *(
                        f"{layer[group][key][0]:.3%}"
                        for group in ("web", "argument", "rules")
                    ),
                    f"{layer['rules'][key][1]:.3%}",
                )
            )
    return [
        "### Can we suppress the calculation update on tool inputs?",
        "",
        "The [input projection](ACTIVATIONS.md#can-we-keep-the-calculation-update-away-from-tool-inputs) removes responses on the calibration positions used to write tool commands and supplied-evidence answers. Each control reflects the new weights around the original adapter's input row space. Rank four retains the largest four singular components after projection. Starts count predicted first tokens on the independent catalog. All files share the same base.",
        "",
        "| File | Rank | Added parameters | Added bytes | Starts missing /24 | Starts supplied /24 |",
        "|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
        "Dimension counts retained calibration directions. Displacement compares the rounded weight change with the original calculation update. Calibration, Web, Argument and Rules compare response energy with that of the calculation update at identical inputs. Web covers independent starts. Argument covers later positions in the independent command probe. Rules uses replication puzzle inputs. Rule error compares the difference in responses with the parent response. All ratios use squared norms. End-to-end behavior is assessed separately.",
        "",
        "| File | Layer | Dimension | Positions | Displacement | Calibration | Web | Argument | Rules | Rule error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    cfg = config()
    result = p.execute(cfg, trial)
    if config() != cfg:
        raise ValueError("Changed parent")
    validate(cfg, result)
    write(DONE, {"config": cfg, "data": result, "digest": digest(result)})
    checked()
