"""Preserve a teacher edit on route activations and attenuate it on other inputs."""

import argparse
import math
from contextlib import contextmanager

import condition_study as tools
import selective_fit as s
import trace_width as w
from core_fit import backbone_of
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from logic_patch import signature
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import encode
from width_study import read

ARMS = {"full": "Full update", "selective": "Activation fit", "scale": "Matched norm"}
TARGET = "routes"
CONTEXTS = (TARGET, "evidence", "work")
RIDGE = 0.01
BATCH = 12


def name(role, arm):
    if role not in s.SOURCES or arm not in ARMS:
        raise ValueError("Unknown selective edit")
    return f"preserve_{role}_{arm}"


def marker(role):
    if role not in s.SOURCES:
        raise ValueError("Unregistered source")
    return s.ROOT / (role + "-changed.json")


def examples(split):
    if split == "fit":
        rows = s.depth.supervision()["mapped"]
        # Whole families, equally many original and renamed tables.
        routes = rows[:72] + s.route_shift.paired(rows, "permuted")[:72]
        evidence = [q.training() for q in tools.panel("fit")][:128]
        work = w.questions("fit")[::4]
    elif split == "check":
        routes = [
            {"system": s.depth.DIRECT, "user": q.prompt, "gold": q.gold}
            for q in s.depth.panel("depth_projection")[:72]
        ]
        evidence = [q.training() for q in tools.panel("replicate")][:64]
        work = w.questions("check")[::2]
    else:
        raise ValueError("No training on held-out deployments")
    return routes, evidence, work


def spec(role):
    train, check = (examples(k) for k in ("fit", "check"))
    texts = [r["user"] for a in (train, check) for part in a[:2] for r in part]
    texts.extend(q.prompt for a in (train, check) for q in a[2])
    if len(set(texts)) != len(texts):
        raise ValueError("Repeated input")
    return {
        "fit": s.verified(role),
        "inputs": digest([train, check]),
        "length": w.LIMIT,
        "ridge": RIDGE,
        "batch": BATCH,
        "version": 1,
    }


def groups(engine, split):
    """Use tokens before the answer only. Never save generated work."""
    import torch

    routes, evidence, work = examples(split)
    for kind, rows in zip(CONTEXTS[:2], (routes, evidence), strict=True):
        for start in range(0, len(rows), BATCH):
            ids = [encode(engine.tok, r)[0] for r in rows[start : start + BATCH]]
            n = max(map(len, ids))
            tokens = torch.tensor(
                [x + [engine.tok.pad_token_id] * (n - len(x)) for x in ids],
                device="cuda",
            )
            ends = torch.tensor([len(x) - 1 for x in ids], device="cuda")
            yield kind, tokens, ends
    for q, generated in w.generate(engine, "preserve-" + split, items=work):
        tokens, n, k = w.encode(engine.tok, q, generated)
        if (k == 0).any():
            raise ValueError("No working positions")
        yield "work", tokens, n + k - 1


def grams(engine, batches):
    import torch

    layers = {i: s.projections(engine)[f"{i}.q"] for i in s.LAYERS}
    sums = {
        tag: {
            i: torch.zeros((x.in_features, x.in_features), device=x.weight.device)
            for i, x in layers.items()
        }
        for tag in CONTEXTS
    }
    lengths = dict.fromkeys(CONTEXTS, 0)
    calls = dict.fromkeys(s.LAYERS, 0)

    def capture(i):
        def hook(module, args):
            x = args[0][mask].contiguous()
            sums[tag][i].add_(torch.mm(x.T, x, out_dtype=torch.float32))
            calls[i] += 1

        return hook

    handles = []
    count = 0
    try:
        for i, layer in layers.items():
            handles.append(layer.register_forward_pre_hook(capture(i)))
        for tag, tokens, ends in batches:
            mask = (
                torch.arange(tokens.shape[1], device=tokens.device)[None, :]
                <= ends[:, None]
            )
            lengths[tag] += int(mask.sum())
            backbone_of(engine)(input_ids=tokens, use_cache=False)
            count += 1
    finally:
        for h in handles:
            h.remove()
    if set(calls.values()) != {count} or min(lengths.values()) < 1:
        raise ValueError("Missing calibration")
    for tag in CONTEXTS:
        for g in sums[tag].values():
            g.div_(lengths[tag])
    return sums, lengths


def fit_inputs(a, target, evidence, work):
    """Solve U(T+P+ridge I) = A T, retaining the trained left factor."""
    import torch

    if (
        target.ndim != 2
        or target.shape[0] != target.shape[1]
        or (
            a.shape[1] != len(target)
            or evidence.shape != target.shape
            or work.shape != target.shape
        )
    ):
        raise ValueError("Invalid second moments")
    normal = target + 0.5 * (evidence + work)
    ridge = normal.diagonal().mean() * RIDGE
    if not (0 < ridge < math.inf):
        raise ValueError("No activity")
    normal.diagonal().add_(ridge)
    rhs = a @ target
    fitted = torch.cholesky_solve(rhs.T, torch.linalg.cholesky(normal)).T
    if (
        not torch.isfinite(fitted).all()
        or (fitted @ normal - rhs).norm() > 0.002 * rhs.norm()
    ):
        raise ValueError("Inaccurate protected edit")
    return fitted


def weights(module, a, b, matrices):

    w0 = module.weight
    if a.shape != (s.SETTINGS["rank"], w0.shape[1]) or b.shape != (
        w0.shape[0],
        a.shape[0],
    ):
        raise ValueError("Changed rank or projection")
    adjusted = fit_inputs(a, *matrices)
    original = s.GAIN * (b @ a)
    filtered = s.GAIN * (b @ adjusted)
    scale = filtered.norm() / original.norm()
    if not 0 < scale < math.inf:
        raise ValueError("Degenerate update")
    return {
        arm: (w0.float() + d).to(w0.dtype)
        for arm, d in (
            ("full", original),
            ("selective", filtered),
            ("scale", original * scale),
        )
    }


def energy(delta, matrix):
    return float(((delta @ matrix) * delta).sum())


def edit(engine, path, train, check):
    from safetensors.torch import load_file

    factors = load_file(str(path), device="cuda:0")
    edits = {k: {} for k in ARMS}
    summary = {k: {tag: 0.0 for tag in (*CONTEXTS, "residual", "norm")} for k in ARMS}
    for key, module in s.projections(engine).items():
        i = int(key.split(".")[0])
        options = weights(
            module,
            factors[key + ".A"],
            factors[key + ".B"],
            [train[tag][i] for tag in CONTEXTS],
        )
        full = options["full"].float() - module.weight.float()
        for arm, value in options.items():
            delta = value.float() - module.weight.float()
            if not torch_valid(delta):
                raise ValueError("Invalid weight change after rounding")
            edits[arm][key] = value
            record = summary[arm]
            record["norm"] += float(delta.square().sum())
            for tag in CONTEXTS:
                record[tag] += energy(delta, check[tag][i])
            record["residual"] += energy(delta - full, check[TARGET][i])
    return edits, summary


def torch_valid(value):
    return 0 < float(value.norm()) < math.inf


@contextmanager
def override(modules, replacements, physical):
    import torch
    import torch.nn.functional as F

    if set(modules) != set(replacements):
        raise ValueError("Missing projection")
    old = {}
    hooks = []
    try:
        for name, module in modules.items():
            new = replacements[name]
            if module.bias is not None or new.shape != module.weight.shape:
                raise ValueError("Incompatible projection")
            if physical:
                old[name] = module.weight
                module.weight = torch.nn.Parameter(new, requires_grad=False)
            else:

                def change(block, args, output, new=new):
                    return F.linear(args[0], new)

                hooks.append(module.register_forward_hook(change))
        yield
    finally:
        for h in hooks:
            h.remove()
        for key, value in old.items():
            modules[key].weight = value


def probe(engine, batches):
    import torch

    output = []
    for _, tokens, ends in batches:
        h = backbone_of(engine)(input_ids=tokens, use_cache=False).last_hidden_state
        final = h[torch.arange(len(ends), device=h.device), ends]
        output.append(engine.model.lm_head(final).float())
    return output


def distances(batches, before, after):
    result = {k: [] for k in CONTEXTS}
    for (kind, _, _), x, y in zip(batches, before, after, strict=True):
        result[kind].extend(
            ((x.softmax(-1) - y.softmax(-1)).abs().sum(-1) / 2).tolist()
        )
    return result


def verified(role):
    data = read(marker(role))
    cfg = spec(role)
    if (
        data["config"] != cfg
        or set(data["results"]) != set(ARMS)
        or data["digest"] != digest(data["results"])
    ):
        raise ValueError("Changed activation regression")
    for arm, record in data["results"].items():
        info = read(LAB / name(role, arm) / "export.json")
        if (
            info["digest"] != record["model"]
            or info["digest"] == cfg["fit"]["spec"]["source"]["digest"]
            or any(
                info[k] != cfg["fit"]["spec"]["source"][k]
                for k in ("parameters", "bytes")
            )
            or any(not math.isfinite(v) or v < 0 for v in record["energy"].values())
            or any(
                len(record["distance"][k]) != n
                or any(not 0 <= v <= 1.0001 for v in record["distance"][k])
                for k, n in zip(CONTEXTS, (72, 64, 16), strict=True)
            )
        ):
            raise ValueError("Unverified native model")
    return data


def run(role):
    import torch

    if marker(role).exists():
        return verified(role)
    cfg = spec(role)
    parent = s.SOURCES[role]
    engine, fp = load_checked(parent)
    if fp != cfg["fit"]["spec"]["source"]["digest"]:
        raise ValueError("Source mismatch")
    results = {}
    with torch.inference_mode():
        fit_batches = list(groups(engine, "fit"))
        check_batches = list(groups(engine, "check"))
        train, sizes = grams(engine, fit_batches)
        check, lengths = grams(engine, check_batches)
        print("Captured", sizes, lengths, flush=True)
        mods = s.projections(engine)
        edits, summary = edit(
            engine, s.path(role).with_suffix(".safetensors"), train, check
        )
        del train, check, fit_batches
        before = probe(engine, check_batches)
        expected = signature(before)
        for arm, changes in edits.items():
            folder = LAB / name(role, arm)
            tmp = folder.with_suffix(".partial")
            with override(mods, changes, False):
                simulated = probe(engine, check_batches)
            replay = signature(simulated)
            if (
                signature(probe(engine, check_batches)) != expected
                or replay == expected
            ):
                raise ValueError("Invalid intervention or rollback")
            with override(mods, changes, True):
                if signature(probe(engine, check_batches)) != replay:
                    raise ValueError(
                        "Weight edit failed to reproduce the activation intervention"
                    )
                if not folder.exists():
                    tmp.mkdir(exist_ok=True)
                    store(engine, tmp)
                    write(tmp / "selection.json", {"config": cfg, "arm": arm})
                    tmp.rename(folder)
                if (
                    read(folder / "selection.json") != {"config": cfg, "arm": arm}
                    or fingerprint(engine.model)
                    != read(folder / "export.json")["digest"]
                ):
                    raise ValueError("Existing checkpoint conflict")
            if (
                fingerprint(engine.model) != fp
                or signature(probe(engine, check_batches)) != expected
            ):
                raise ValueError("Original model changed")
            child, edited = load_checked(name(role, arm))
            if signature(probe(child, check_batches)) != replay:
                raise ValueError("Reload failed")
            del child
            results[arm] = {
                "model": edited,
                "energy": summary[arm],
                "distance": distances(check_batches, before, simulated),
                "probe": replay,
            }
            print("Verified", role, arm, flush=True)
    write(
        marker(role),
        {
            "config": cfg,
            "fit_tokens": sizes,
            "test_tokens": lengths,
            "results": results,
            "digest": digest(results),
        },
    )
    return verified(role)


def job(role):
    from campaign import Work

    return Work(
        "selective-edit-" + role,
        marker(role),
        ("./torch-run", "selective_edit.py", role),
        (s.path(role),),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=s.SOURCES)
    run(parser.parse_args().role)
