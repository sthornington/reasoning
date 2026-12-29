"""Distill the full student on matching histories in the narrower student's own adapter."""

import math
from contextlib import ExitStack
from statistics import mean

import rule_balance_exchange as ex
import rule_narrow_card as c
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

anchor, narrow, m, fit = c.anchor, c.narrow, c.m, c.fit
PARENT = "shield"
ARMS = ("prefix-own", "prefix-source", "prefix-permuted")
ROOT = ex.ROOT / "edit"
DONE = ROOT / "fit.json"
SITES = c.SITES
FITTER = 8
SHORTLIST = 8
COUNT = 4
SAMPLES = 24
CAP = 192
SEED = 241980


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown prefix edit")
    return ROOT / (name + ".gguf")


def job():
    from campaign import Work

    return Work(
        "balance-prefix-edit",
        DONE,
        ("./torch-run", "rule_prefix_edit.py"),
        (ex.INPUTS, narrow.DONE, *(ex.marker(k, "draft") for k in ex.ROLES)),
    )


def config():
    return {
        "version": 1,
        "parent": narrow.checked()["files"][PARENT]["sha256"],
        "base": narrow.config(),
        "sources": [read(ex.marker(k, "draft"))["digest"] for k in ex.ROLES],
        "inputs": ex.PIN,
        "fit": FITTER,
        "candidates": SHORTLIST,
        "count": COUNT,
        "samples": SAMPLES,
        "cap": CAP,
        "seed": SEED,
    }


def batches(prompts, streams, engine, device="cuda"):
    import torch

    ns = ex.lengths(streams)
    result = {role: [] for role in ex.ROLES}
    for j, shortest in enumerate(ns):
        # If a path stops immediately, sample just the opening decision.
        # The placeholder label is never evaluated or passed to the model.
        width = max(1, min(CAP, shortest))
        ix = slice(4 * j, 4 * j + 4)
        n = min(SAMPLES, width)
        sample = [a * (width - 1) // max(1, n - 1) for a in range(n)]
        for role in ex.ROLES:
            pairs = [
                (p, w[:width] or [2])
                for p, w in zip(prompts[ix], streams[role][ix], strict=True)
            ]
            x, (rows, cols, _) = m.nt.transfer.batch(
                pairs, engine.tok.pad_token_id, device
            )
            take = torch.tensor(
                [a * width + i for a in range(4) for i in sample], device=device
            )
            result[role].append((x, (rows[take], cols[take])))
    return result


def states(engine, batch):
    x, (rows, cols) = batch
    h = m.base.core.backbone_of(engine)(input_ids=x, use_cache=False).last_hidden_state
    return h[rows, cols]


def loss(engine, h, teacher):
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        targets = F.log_softmax(engine.model.lm_head(teacher).float(), dim=1)
    predicted = F.log_softmax(engine.model.lm_head(h).float(), dim=1)
    err = F.kl_div(predicted, targets, log_target=True, reduction="batchmean")
    return err, (predicted.argmax(1) != targets.argmax(1)).sum().item()


def projection_norm(a, b):
    import torch

    aa, bb = a.double(), b.double()
    return float(2 * torch.sqrt(((bb.T @ bb) * (aa @ aa.T)).sum()))


def direction(gradient, out):
    import torch

    # Constrain the effective matrix 2*B*dA. This is steepest descent in
    # its Frobenius norm even if the output columns are not orthonormal.
    b = out.double()
    step = -torch.linalg.solve(b.T @ b, gradient.double())
    length = projection_norm(step, b)
    if not 0 < length < math.inf:
        raise ValueError("Empty direction")
    step = step / length
    return step.float(), float(-(gradient.double() * step).sum())


def gradients(engine, bases, tasks):
    import torch

    total = {}
    with torch.enable_grad():
        for batch, teacher in tasks:
            inputs = {}
            offsets = {}

            def at(i, batch=batch, inputs=inputs, offsets=offsets):
                def hook(module, args, out):
                    ix = batch[1]
                    inputs[i] = args[0][ix].detach()
                    offsets[i] = torch.zeros_like(out[ix], requires_grad=True)
                    y = out.clone()
                    y[ix] = out[ix] + offsets[i]
                    return y

                return hook

            with ExitStack() as stack:
                for i, l in enumerate(m.base.core.layers_of(engine)):
                    stack.enter_context(l.mlp.down_proj.register_forward_hook(at(i)))
                err, _ = loss(engine, states(engine, batch), teacher)
                gs = torch.autograd.grad(err, [offsets[i] for i in SITES])
            for i, g in zip(SITES, gs, strict=True):
                b = bases[i][1][:, c.RANK :].float()
                v = 2 * (g.float() @ b).T @ inputs[i].float()
                total[i] = total.get(i, 0) + v / len(tasks)
    return {i: direction(total[i], bases[i][1][:, c.RANK :]) for i in SITES}


def propose(original, own, source, i):
    import torch

    a, b = original
    order = torch.randperm(
        own.shape[1], generator=torch.Generator().manual_seed(SEED + i)
    )
    result = {}
    sizes = []
    for name, step in zip(
        ARMS, (own, source, own[:, order.to(own.device)]), strict=True
    ):
        w = a[c.RANK :]
        if step.shape != w.shape:
            raise ValueError("Unexpected update")
        new = (w.float() + step).to(w)
        strength = projection_norm(new.float() - w.float(), b[:, c.RANK :])
        if not abs(strength - 1) < 0.01:
            raise ValueError("Unequal edit norms")
        sizes.append(strength)
        result[name] = (torch.cat([a[: c.RANK], new]), b)
    if max(sizes) / min(sizes) >= 1.01:
        raise ValueError("Unmatched effective strength")
    return result, sizes


def measure(engine, tasks, site=None, delta=None):
    import torch.nn.functional as F

    values = []
    for batch, target in tasks:

        def displace(module, args, out, batch=batch):
            ix = batch[1]
            z = F.linear(
                F.linear(args[0][ix].float(), delta[0].float()), delta[1].float()
            )
            changed = out.clone()
            changed[ix] += (2 * z).to(out)
            return changed

        with ExitStack() as stack:
            if site is not None:
                l = m.base.core.layers_of(engine)[site]
                stack.enter_context(l.mlp.down_proj.register_forward_hook(displace))
            kl, wrong = loss(engine, states(engine, batch), target)
        values.append([len(target), wrong, kl.item()])
    return values


def intervene(engine, tasks, directions, bases, sites):
    baseline = measure(engine, tasks)
    result = {}
    for i in sites:
        a = directions[i][0]
        b = bases[i][1][:, c.RANK :]
        arms = [measure(engine, tasks, i, (s * a, b)) for s in (1, -1)]
        plus, minus = [
            mean(x[-1] - y[-1] for x, y in zip(baseline, v, strict=True)) for v in arms
        ]
        result[i] = [plus, minus, (plus - minus) / 2]
        print("Measured", i, round(result[i][-1], 6), flush=True)
    if baseline != measure(engine, tasks):
        raise ValueError("Changed rollback")
    return result


def choose(values, n):
    if len(values) < n or any(not math.isfinite(z) for z in values.values()):
        raise ValueError("Invalid candidates")
    return sorted(sorted(values, key=lambda i: (-values[i], i))[:n])


def study(engine, gg, inputs, weights):
    held = {k: v[ex.FAMILIES :] for k, v in inputs.items()}
    own = inputs[PARENT]
    directions = {}

    def diagnostic(params):
        with fit.attach(engine, SITES, params):
            return {k: measure(engine, v) for k, v in held.items()}

    baseline = diagnostic(weights)
    with fit.attach(engine, SITES, weights):
        for k in ex.ROLES:
            directions[k] = gradients(engine, weights, inputs[k][:FITTER])
            print("Estimated", k, flush=True)
        dirs = directions[PARENT]
        short = choose({i: d[1] for i, d in dirs.items()}, SHORTLIST)
        screen = intervene(engine, own[FITTER : ex.FAMILIES], dirs, weights, short)
        sites = choose({i: v[-1] for i, v in screen.items()}, COUNT)
    proposed = {k: list(weights) for k in ARMS}
    norms = {}
    for i in sites:
        updates, norms[i] = propose(
            weights[i], dirs[i][0], directions["during"][i][0], i
        )
        for name, pair in updates.items():
            proposed[name][i] = pair
    # No check-set effect is used for site or edit selection.
    with fit.attach(engine, SITES, weights):
        repeat = intervene(engine, held[PARENT], dirs, weights, sites)
    files = {}
    tests = {PARENT: baseline}
    for name, params in proposed.items():
        prior = diagnostic(params)
        out = path(name)
        saved = fit.down_lora.export(gg, out, params, layers=SITES, alpha=4 * c.RANK)
        if diagnostic(saved) != prior:
            raise ValueError("Reload changed predictions")
        files[name] = {"sha256": checksum(out), "bytes": out.stat().st_size}
        tests[name] = prior
        print("Verified", name, flush=True)
    if diagnostic(weights) != baseline:
        raise ValueError("Baseline did not restore")
    return {
        "sites": [
            [i, dirs[i][1], screen.get(i), repeat.get(i), norms.get(i)] for i in SITES
        ],
        "files": files,
        "tests": tests,
    }


def validate(data, budget):
    rows = data["sites"]
    if [r[0] for r in rows] != list(SITES) or any(
        not 0 < r[1] < math.inf for r in rows
    ):
        raise ValueError("Invalid layer scores")
    short = choose({r[0]: r[1] for r in rows}, SHORTLIST)
    if [r[0] for r in rows if r[2] is not None] != short:
        raise ValueError("Changed derivative shortlist")
    selected = choose(
        {i: record[-1] for i, _, record, _, _ in rows if record is not None}, COUNT
    )
    for i, _, screen, repeat, sizes in rows:
        if (i in selected) != (repeat is not None) or (i in selected) != (
            sizes is not None
        ):
            raise ValueError("Changed selected sites")
        for arm in (screen, repeat):
            if arm is None:
                continue
            plus, minus, score = arm
            if not all(map(math.isfinite, arm)) or score != (plus - minus) / 2:
                raise ValueError("Invalid signed effects")
        if sizes is not None and (
            len(sizes) != len(ARMS)
            or any(not abs(v - 1) < 0.01 for v in sizes)
            or max(sizes) / min(sizes) >= 1.01
        ):
            raise ValueError("Mismatched intervention strengths")
    files = data["files"]
    if (
        set(files) != set(ARMS)
        or len({v["sha256"] for v in files.values()}) != len(ARMS)
        or any(v["bytes"] != budget for v in files.values())
    ):
        raise ValueError("Changed deployment budget or missing control")
    tests = data["tests"]
    if set(tests) != {PARENT, *ARMS}:
        raise ValueError("Missing deployment")
    expected = None
    for groups in tests.values():
        if set(groups) != set(ex.ROLES):
            raise ValueError("Missing writer")
        for values in groups.values():
            ns = [v[0] for v in values]
            if len(values) != ex.FAMILIES or (expected is not None and ns != expected):
                raise ValueError("Unmatched histories")
            expected = ns
            for n, changed, kl in values:
                if not (
                    type(n) is int
                    and 4 <= n <= 4 * SAMPLES
                    and n % 4 == 0
                    and type(changed) is int
                    and 0 <= changed <= n
                    and -1e-5 <= kl < math.inf
                ):
                    raise ValueError("Bad token comparison")


def checked(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if config() != doc["config"] or doc["digest"] != digest(data):
        raise ValueError("Changed prefix study")
    validate(data, narrow.path(PARENT).stat().st_size)
    for k, f in data["files"].items():
        if checksum(path(k)) != f["sha256"] or path(k).stat().st_size != f["bytes"]:
            raise ValueError("Changed prefix adapter")
    return data


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    streams = {k: ex.checked(k, "draft")["work"] for k in ex.ROLES}
    prompts = ex.ordered(read(ex.INPUTS))
    gg = m.base.tensors.library()
    src, _ = m.layer_trial.file_info(anchor.MODEL)
    book = m.base.decode(gg, src, cfg["base"]["parent"])
    cut = narrow.verify_cut(gg, book, cfg["base"])
    engine, _ = m.load_deployed(gg, book)
    before = m.base.fingerprint(engine.model)
    inputs = batches(prompts, streams, engine)
    with torch.no_grad():
        with fit.attach(engine, anchor.SITES, c.rank.original(gg, "cuda", "during")):
            tasks = {
                k: [(b, states(engine, b).detach()) for b in v]
                for k, v in inputs.items()
            }
        with narrow.narrower(engine, cut):
            data = study(engine, gg, tasks, c.parent(gg))
    if (
        before != m.base.fingerprint(engine.model)
        or checksum(narrow.MODEL) != cfg["base"]["base"]
        or cfg != config()
    ):
        raise ValueError("Changed baseline")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified prefix edits", flush=True)


if __name__ == "__main__":
    run()
