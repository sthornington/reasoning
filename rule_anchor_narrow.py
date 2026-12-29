"""Repair a physical channel cut in two passes with separated activation spaces."""

import math
from contextlib import ExitStack, contextmanager, nullcontext

import block_cut as cut
import rule_rank_sort as rank
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

anchor, fit, m = rank.anchor, rank.fit, rank.m
ROOT = anchor.ROOT / "narrow"
DONE = ROOT / "repaired.json"
BASE = "cut-joint"
MODEL = cut.path(BASE)
PARENT = "during"
LAYERS = list(range(26))
RANK = 32
GAIN = 0.5
RIDGE = 0.05
SEED = 972361
DOUBLE = ("free", "shield", "shuffle")
ARMS = ("bare", "slice", "core", *DOUBLE)
ROLES = (PARENT, *ARMS)
PARTS = ("native", "transfer")
GROUPS = ("native-fit", "native-check", "transfer-fit", "transfer-check")


def job():
    from campaign import Work

    return Work(
        "rule-anchor-narrow",
        DONE,
        ("./torch-run", "rule_anchor_narrow.py"),
        (anchor.DONE, cut.DONE, MODEL),
    )


def path(key):
    if key not in ARMS[1:]:
        raise ValueError("Unknown repair")
    return ROOT / (key + ".gguf")


def layout():
    records = read(cut.DONE)["records"]
    cut.validate(records)
    return [r[BASE]["drop"] for r in records]


def config():
    meta = cut.checked(BASE)
    parent = anchor.config()["model"]
    if meta["parent"] != parent or meta["width"] != cut.WIDTH:
        raise ValueError("Different channel cut")
    return {
        "version": 1,
        "base": meta["sha256"],
        "bytes": meta["bytes"],
        "parameters": meta["parameters"],
        "layout": digest(layout()),
        "parent": parent,
        "during": anchor.checked()[PARENT]["sha256"],
        "inputs": digest(anchor.config()),
        "seed": SEED,
        "rank": RANK,
        "gain": GAIN,
        "ridge": RIDGE,
        "width": cut.WIDTH,
    }


def data():
    train, native = anchor.material(True)
    groups = [*native, *(a + b for a, b in train[:2])]
    if [len(g) for g in groups] != [4, 4, 16, 16] or [
        len(anchor.unique(g)) for g in groups
    ] != [2464, 2162, 1414, 1422]:
        raise ValueError("Changed coverage")
    if len({tuple(x) for g in groups for x, _ in g}) != sum(map(len, groups)):
        raise ValueError("Duplicate prompts")
    return groups


def keep_ids(removed):
    if (
        len(removed) != cut.COUNT - cut.KEEP
        or removed != sorted(set(removed))
        or not set(removed) < set(range(cut.COUNT))
        or removed[-1] != cut.COUNT - 1
    ):
        raise ValueError("Missing channel plan")
    return [j for j in range(m.WIDTH) if j // cut.BLOCK not in removed]


def verify_cut(gg, parent, cfg):
    import numpy as np

    short = m.base.decode(gg, MODEL, cfg["base"])
    drops = layout()
    changed = {key: i for i in LAYERS for key in cut.f.o.names(i)}
    if set(short) != set(parent) or set(parent) != set(m.base.tensors.native_names()):
        raise ValueError("Different tensor inventory")
    for name, src in parent.items():
        dst = short[name]
        values = (
            src.data
            if name not in changed
            else cut.select_tensor(src, changed[name], drops[changed[name]])
        )
        if src.tensor_type != dst.tensor_type or not np.array_equal(
            values.ravel(), dst.data.ravel()
        ):
            raise ValueError("Changed surviving codes")
    return short


@contextmanager
def narrower(engine, book):
    core = m.base.core
    before = core.remember(engine)
    try:
        for i, layer in enumerate(core.layers_of(engine)):
            trio = tuple(
                m.base.tensors.decode(book[k], "cuda") for k in cut.f.o.names(i)
            )
            if [tuple(t.shape) for t in trio] != [(cut.WIDTH, m.HIDDEN)] * 2 + [
                (m.HIDDEN, cut.WIDTH)
            ]:
                raise ValueError("Wrong shape on reload")
            core.assign(layer, trio)
        yield
    finally:
        core.restore(engine, before)


def basis_for(q, name, i):
    import torch

    if name == "free":
        return None
    if name == "shield":
        return q
    if name != "shuffle":
        raise ValueError("Unknown transfer")
    perm = torch.randperm(len(q), generator=torch.Generator().manual_seed(SEED + i))
    return q[perm.to(q.device)]


def solve(x, error, q=None, k=RANK):
    """Reduced-rank ridge on normalized rows, constrained in feature space."""
    import torch

    if (
        x.ndim != 2
        or error.ndim != 2
        or len(x) != len(error)
        or not 0 < k <= min(*x.shape, error.shape[1])
    ):
        raise ValueError("Bad regression dimensions")
    x = x.float()
    norm = x.norm(dim=1, keepdim=True)
    if not torch.all(norm > 0):
        raise ValueError("Zero input")
    z = x / norm
    y = error.float() * (GAIN / norm)
    if q is not None:
        z = anchor.project(z, q)
    # Restrict the row space of the output to the leading right singular
    # vectors of the fitted response in the augmented ridge problem.
    eig, u = torch.linalg.eigh(z @ z.T)
    eig = eig.clamp_min(0)
    target = u.T @ y
    weighted = (eig / (eig + RIDGE)).sqrt()[:, None] * target
    _, left = torch.linalg.eigh(weighted @ weighted.T)
    b, _ = torch.linalg.qr(weighted.T @ left[:, -k:], mode="reduced")
    a = (u @ ((target @ b) / (eig + RIDGE)[:, None])).T @ z
    if q is not None:
        a = anchor.project(a, q)
    pair = (a.half(), (b * 0.5).half())
    if not all(torch.isfinite(v).all() and v.norm() > 0 for v in pair):
        raise ValueError("Degenerate correction")
    return pair


def combine(pair, added):
    import torch

    return (
        torch.cat([pair[0], added[0]], dim=0),
        torch.cat([pair[1], added[1]], dim=1),
    )


def visit(engine, batch, points, target=None, name=None, base=None, spaces=None):
    """Fit at the pre-residual site, so later layers receive the actual intervention."""
    states, factors, pending, info = [], [], {}, []
    if name is not None and name not in ("core", *DOUBLE):
        raise ValueError("Invalid phase")

    def capture(module, args):
        if pending:
            raise ValueError("Unexpected layer")
        pending["skip"] = args[0][points]

    def edit(module, args, out):
        i = len(factors)
        skip = pending.pop("skip")
        x = args[0][points]
        actual = out[points]
        if name != "core":
            actual = actual + fit.down_lora.adapter(x, *base[i])
        error = target[i].float() - (skip + actual).float()
        if name == "core":
            q, _ = anchor.basis(x)
            spaces.append(q)
            pair = solve(x, error)
            leak = 0.0
        else:
            q = spaces[i]
            pair = solve(x, error, basis_for(q, name, i))
            a = pair[0].float()
            leak = float((a @ q).norm() / a.norm())
            pair = combine(base[i], pair)
        factors.append(pair)
        new = out + fit.down_lora.adapter(args[0], *pair)
        remaining = target[i].float() - (skip + new[points]).float()
        info.append([float(remaining.norm() / error.norm()), leak])
        print("Layer", name, i, *(round(v, 6) for v in info[-1]), flush=True)
        return new

    def save(module, args, out):
        states.append(out[points])

    with ExitStack() as stack:
        for layer in m.base.core.layers_of(engine):
            if name:
                stack.enter_context(
                    layer.post_attention_layernorm.register_forward_pre_hook(capture)
                )
                stack.enter_context(layer.mlp.down_proj.register_forward_hook(edit))
            stack.enter_context(layer.register_forward_hook(save))
        m.base.core.backbone_of(engine)(input_ids=batch[0], use_cache=False)
    if pending or len(states) != len(LAYERS) or (name and len(factors) != len(states)):
        raise ValueError("Lost layer")
    return states, factors, info


def spec(name):
    if name == "slice":
        return anchor.SITES, 4
    if name == "core" or name in DOUBLE:
        return LAYERS, RANK if name == "core" else RANK * 2
    raise ValueError("Unknown repair")


def parameters(name):
    sites, k = spec(name)
    return len(sites) * k * (cut.WIDTH + m.HIDDEN)


def diagnostic(results):
    if set(results) != set(ROLES):
        raise ValueError("Missing arm")
    rows = {}
    for name, answers in results.items():
        rows[name] = {}
        for j, (group, (top, loss)) in enumerate(zip(GROUPS, answers, strict=True)):

            def changes(key, top=top, j=j):
                return sum(a != b for a, b in zip(top, results[key][j][0], strict=True))

            if len(loss) != len(top):
                raise ValueError("Truncated loss")
            rows[name][group] = [
                len(top),
                changes(PARENT),
                changes("core"),
                sum(loss) / len(loss),
            ]
    return rows


def validate(result):
    files = result["files"]
    if (
        set(files) != set(ARMS[1:])
        or len({v["sha256"] for v in files.values()}) != len(files)
        or len({files[k]["bytes"] for k in DOUBLE}) != 1
    ):
        raise ValueError("Unmatched deployments")
    for name, item in files.items():
        if not (2 * parameters(name) < item["bytes"] < 2 * parameters(name) + 65536):
            raise ValueError("Implausible storage")
        if len(item["layers"]) != (0 if name == "slice" else len(LAYERS)):
            raise ValueError("Missing layer")
        for error, leak in item["layers"]:
            if not (
                0 <= error < math.inf
                and 0 <= leak <= 1.001
                and (name != "shield" or leak < 0.01)
            ):
                raise ValueError("Invalid discrepancy or leakage")
    rows = result["predictions"]
    if set(rows) != set(ROLES):
        raise ValueError("Incomplete measurements")
    for name, group in rows.items():
        if set(group) != set(GROUPS):
            raise ValueError("Incomplete diagnostics")
        for k, (n, d, c, loss) in group.items():
            if not (
                0 < n == rows[PARENT][k][0]
                and 0 <= d <= n
                and 0 <= c <= n
                and 0 <= loss < math.inf
                and (name != PARENT or not d)
                and (name != "core" or not c)
                and abs(d - c) <= rows[PARENT][k][2] <= d + c
            ):
                raise ValueError("Invalid comparison")


def checked(file=None):
    rec = read(file or DONE)
    result = rec["data"]
    if rec["config"] != config() or rec["digest"] != digest(result):
        raise ValueError("Changed repair")
    validate(result)
    for name, item in result["files"].items():
        if (
            checksum(path(name)) != item["sha256"]
            or path(name).stat().st_size != item["bytes"]
        ):
            raise ValueError("Changed factors")
    return result


def study(engine, gg, short, groups):
    import torch

    batches = [m.nt.transfer.batch(g, engine.tok.pad_token_id, "cuda") for g in groups]
    points = [
        tuple(batch[0].new_tensor(anchor.unique(g)).T)
        for batch, g in zip(batches, groups, strict=True)
    ]
    parent = rank.original(gg, "cuda", PARENT)

    def observe(params=None, sites=LAYERS):
        with fit.attach(engine, sites, params) if params else nullcontext():
            return [rank.predictions(engine, b) for b in batches]

    results = {PARENT: observe(parent, anchor.SITES)}
    with fit.attach(engine, anchor.SITES, parent):
        target = {j: visit(engine, batches[j], points[j])[0] for j in (0, 2)}
    spaces = []
    files = {}

    def publish(name, params, info, states=None, j=None):
        sites, k = spec(name)
        if len(params) != len(sites) or any(
            a.shape != (k, cut.WIDTH) or b.shape != (m.HIDDEN, k) for a, b in params
        ):
            raise ValueError("Incorrect factor shapes")
        loaded = fit.down_lora.export(gg, path(name), params, layers=sites, alpha=k * 2)
        if states is not None:
            with fit.attach(engine, sites, loaded):
                replay = visit(engine, batches[j], points[j])[0]
            if any(not torch.equal(s, v) for s, v in zip(states, replay, strict=True)):
                raise ValueError("The deployed correction differs from the fit")
        results[name] = observe(loaded, sites)
        files[name] = {
            "bytes": path(name).stat().st_size,
            "sha256": checksum(path(name)),
            "layers": info,
        }
        print("Reloaded", name, files[name]["bytes"], flush=True)
        return loaded

    with narrower(engine, short):
        results["bare"] = observe()
        drops = layout()
        sliced = [
            (a[:, keep_ids(drops[i])], b)
            for i, (a, b) in zip(anchor.SITES, parent, strict=True)
        ]
        publish("slice", sliced, [])
        states, params, info = visit(
            engine, batches[0], points[0], target[0], "core", spaces=spaces
        )
        core = publish("core", params, info, states, 0)
        for key in DOUBLE:
            states, params, info = visit(
                engine, batches[2], points[2], target[2], key, core, spaces
            )
            publish(key, params, info, states, 2)
        if results["bare"] != observe():
            raise ValueError("Removal changed bare responses")
    if results[PARENT] != observe(parent, anchor.SITES):
        raise ValueError("Restoring width failed")
    return {"files": files, "predictions": diagnostic(results)}


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    groups = data()
    src, _ = m.layer_trial.file_info(anchor.MODEL)
    gg = m.base.tensors.library()
    book = m.base.decode(gg, src, cfg["parent"])
    short = verify_cut(gg, book, cfg)
    engine, _ = m.load_deployed(gg, book)
    before = m.base.fingerprint(engine.model)
    with torch.no_grad():
        result = study(engine, gg, short, groups)
    if (
        m.base.fingerprint(engine.model) != before
        or checksum(src) != cfg["parent"]
        or checksum(MODEL) != cfg["base"]
        or cfg != config()
    ):
        raise ValueError("Changed model")
    validate(result)
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(result), "data": result})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified narrow repairs", flush=True)


if __name__ == "__main__":
    run()
