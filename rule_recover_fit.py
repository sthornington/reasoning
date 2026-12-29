"""Fit identical teacher lessons to alternative placements on a physically smaller student."""

import math
import sys
from contextlib import ExitStack, contextmanager

import down_lora
import rule_recover_lessons as lessons
import rule_recover_open as opening
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

m = lessons.m
RATE = 0.0007
TOTAL = 64
PARAMETERS = TOTAL * (m.WIDTH + m.HIDDEN)


FAMILIES = {
    "stage": ("stage-hard", "stage-soft", "stage-free", "stage-guard", "stage-sham"),
    "original": m.METHODS,
    "open": tuple(opening.PLACEMENTS),
    "self": (
        "self-short",
        "self-chain",
        "self-math",
        "self-both",
        "self-best",
        "self-other",
    ),
}


def family_of(method):
    for name, methods in FAMILIES.items():
        if method in methods:
            return name
    raise ValueError("Unregistered arm")


def marker(k, family="original"):
    if family not in FAMILIES or (family in ("self", "stage") and k != "sequence4"):
        raise ValueError("Unregistered family")
    prefix = "" if family == "original" else family + "-"
    return m.folder(k) / (prefix + "trained.json")


def path(k, method):
    marker(k, family_of(method))
    return m.folder(k) / (method + ".gguf")


def job(k, family="original"):
    from campaign import Work

    if family == "stage":
        import rule_recover_native as native

        return Work(
            "rule-recover-stage-fit-" + k,
            marker(k, family),
            ("./torch-run", "rule_recover_stage.py"),
            (native.DONE, opening.DONE, marker(k)),
        )
    if family == "self":
        import rule_recover_residual as residual

        return Work(
            "rule-recover-self-fit-" + k,
            marker(k, family),
            ("./torch-run", "rule_recover_fit.py", k, "self"),
            (residual.DONE, marker(k)),
        )
    if family == "open":
        return Work(
            "rule-recover-open-fit-" + k,
            marker(k, family),
            ("./torch-run", "rule_recover_fit.py", k, "open"),
            (opening.DONE, marker(k)),
        )
    return Work(
        "rule-recover-fit-" + k,
        marker(k, family),
        ("./torch-run", "rule_recover_fit.py", k),
        (lessons.DONE, m.marker(k)),
    )


def config(k, family="original"):
    marker(k, family)
    if family == "stage":
        import rule_recover_stage

        return rule_recover_stage.config()
    data, _ = m.checked(k)
    sites = data["sites"]
    extra = {}
    if family == "open":
        sites = {
            method: sites[original] for method, original in opening.PLACEMENTS.items()
        }
    elif family == "self":
        import rule_recover_self as study

        if tuple(study.SKILLS) != FAMILIES[family]:
            raise ValueError("Inconsistent curricula")
        sites = dict.fromkeys(FAMILIES[family], sites["spread"])
        extra["study"] = study.spec()
    return {
        "version": 1,
        "seed": m.SEED,
        "rate": RATE,
        "rank_budget": TOTAL,
        "map": digest(data),
        "sites": sites,
        "model": m.config(k)["model"],
        "training": digest(read(opening.DONE if family == "open" else lessons.DONE)),
        **extra,
    }


def weights(target, reason):
    n = len(target)
    if n < 2 or target[-1] != 2:
        raise ValueError("Unterminated lesson")
    if not reason:
        return [1 / n] * n
    a, answer = lessons.work.split(target)
    if a < 2 or len(answer) < 2:
        raise ValueError("Missing work or answer")
    return [0.5 / a] * a + [0.5 / len(answer)] * len(answer)


def init(sites, width=m.WIDTH, height=m.HIDDEN, device="cuda"):
    import torch

    if len(sites) not in (4, 16) or sorted(set(sites)) != sites or sites[0] < 0:
        raise ValueError("Unsupported site allocation")
    rank = TOTAL // len(sites)
    params = []
    for _ in sites:
        a = torch.empty((rank, width), device=device)
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        b = torch.zeros((height, rank), device=device)
        params.append((torch.nn.Parameter(a), torch.nn.Parameter(b)))
    return params


@contextmanager
def attach(engine, sites, params):
    layers = m.base.core.layers_of(engine)

    def change(a, b):
        def hook(module, args, out):
            return out + down_lora.adapter(args[0], a, b)

        return hook

    with ExitStack() as stack:
        for idx, (a, b) in zip(sites, params, strict=True):
            down = layers[idx].mlp.down_proj
            if (
                down.weight.shape != (b.shape[0], a.shape[1])
                or b.shape[1] != a.shape[0]
                or down_lora.ALPHA / down_lora.RANK != 2
            ):
                raise ValueError("Mismatched projection")
            stack.enter_context(down.register_forward_hook(change(a, b)))
        yield


def group_loss(engine, group, reason):
    import torch
    import torch.nn.functional as F

    batch = m.nt.transfer.batch(group, engine.tok.pad_token_id, "cuda")
    logits, labels = m.nt.forward(engine, batch)
    token = F.cross_entropy(logits, labels, reduction="none")
    w = torch.tensor(
        [v for _, target in group for v in weights(target, reason)], device=token.device
    )
    return (token * w).sum() / len(group)


def train(engine, sites, schedule, study=None, method=None, *, constrain=None):
    import torch

    torch.manual_seed(m.SEED)
    params = init(sites)
    if constrain is not None:
        constrain(params)
    flat = [v for pair in params for v in pair]
    if sum(v.numel() for v in flat) != PARAMETERS:
        raise ValueError("Wrong parameter budget")
    opt = torch.optim.AdamW(
        flat, lr=RATE, betas=(0.9, 0.98), weight_decay=0, fused=True
    )
    losses = []
    with torch.enable_grad(), attach(engine, sites, params):
        for j, step in enumerate(schedule, 1):
            opt.param_groups[0]["lr"] = (
                RATE
                * min(j / 5, 1)
                * (0.55 + 0.45 * math.cos(math.pi * j / len(schedule)))
            )
            opt.zero_grad(set_to_none=True)
            if study is not None:
                measures = study.update(engine, method, j - 1, step)
            else:
                measures = []
                for i, group in enumerate(step):
                    loss = group_loss(engine, group, bool(i))
                    (loss / 2).backward()
                    measures.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(flat, 1, error_if_nonfinite=True)
            opt.step()
            if constrain is not None:
                constrain(params)
            losses.append(measures)
            if j in (1, 5, 11, 22, 33, 44):
                print("Step", j, *[round(v, 4) for v in measures], flush=True)
    return [(a.detach().half(), b.detach().half()) for a, b in params], losses


def checked(k, method=None, *, family="original"):
    if method is not None:
        family = family_of(method)
    if family == "stage":
        import rule_recover_stage

        return rule_recover_stage.checked(marker(k, family))
    doc = read(marker(k, family))
    files = doc["files"]
    cfg = config(k, family)
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(files)
        or set(files) != set(cfg["sites"])
        or len({v["sha256"] for v in files.values()}) != len(files)
    ):
        raise ValueError("Changed fit")
    for name in cfg["sites"] if method is None else (method,):
        rec = files[name]
        p = path(k, name)
        if (
            rec["parameters"] != PARAMETERS
            or rec["bytes"] != p.stat().st_size
            or not 2 * PARAMETERS < rec["bytes"] < 2 * PARAMETERS + 65536
            or rec["sha256"] != checksum(p)
            or len(rec["losses"]) != lessons.STEPS
            or any(
                len(step) != 2 or any(not 0 <= v < math.inf for v in step)
                for step in rec["losses"]
            )
        ):
            raise ValueError("Invalid trained artifact")
    return files


def run(k, family="original"):
    import torch

    if family == "stage":
        import rule_recover_stage

        marker(k, family)
        return rule_recover_stage.run()

    torch.set_num_threads(3)
    cfg = config(k, family)
    spec = m.config(k)
    samples = (opening if family == "open" else lessons).checked(True)
    engine, gg = m.rebuild(k, spec)
    fp = m.base.fingerprint(engine.model)
    files = {}
    study = None
    if family == "self":
        from rule_recover_self import Study

        study = Study(engine, spec["keep"], samples)
    with m.reduced(engine, spec["keep"]):
        controls = [q for pair in samples[0] for q in pair[:2]]
        batch = m.nt.transfer.batch(controls, engine.tok.pad_token_id, "cuda")

        def probe():
            with torch.no_grad():
                return m.nt.forward(engine, batch)[0]

        baseline = probe()
        for method in cfg["sites"]:
            sites = cfg["sites"][method]
            print("Fitting", k, method, sites, flush=True)
            schedule = samples if study is None else study.schedule(method)
            factors, losses = train(engine, sites, schedule, study, method)
            if not torch.equal(probe(), baseline):
                raise ValueError("Training changed the base")
            with attach(engine, sites, factors):
                active = probe()
            if not torch.isfinite(active).all() or torch.equal(baseline, active):
                raise ValueError("Inactive edit")
            p = path(k, method)
            loaded = down_lora.export(
                gg, p, factors, layers=sites, alpha=2 * (TOTAL // len(sites))
            )
            with attach(engine, sites, loaded):
                if not torch.equal(active, probe()):
                    raise ValueError("Changed reloaded predictions")
            if not torch.equal(baseline, probe()):
                raise ValueError("Failed rollback")
            files[method] = {
                "sha256": checksum(p),
                "bytes": p.stat().st_size,
                "parameters": PARAMETERS,
                "losses": losses,
            }
            print("Reloaded", method, files[method]["bytes"], flush=True)
    if (
        fp != m.base.fingerprint(engine.model)
        or cfg != config(k, family)
        or checksum(m.large.path(k)) != cfg["model"]
    ):
        raise ValueError("Changed student")
    write(marker(k, family), {"config": cfg, "files": files, "digest": digest(files)})
    checked(k, family=family)


if __name__ == "__main__":
    run(*sys.argv[1:])
