"""Keep native trajectory directions out of a learned 120B-to-3.22B update."""

import math
from contextlib import ExitStack

import rule_recover_native as native
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

fit, m = native.fit, native.m
ROOT = m.ROOT / "anchor"
DONE = ROOT / "trained.json"
ARMS = ("plain", "after", "during", "shuffled")
SITES = [round(i * 25 / 15) for i in range(16)]
MODEL = m.layer_trial.INTACT
SEED = 513901
DIAGNOSTICS = ("arithmetic", "ordering")
SPLITS = ("protected", "reserved")


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown adapter")
    return ROOT / (arm + ".gguf")


def job():
    from campaign import Work

    return Work(
        "rule-anchor-fit",
        DONE,
        ("./torch-run", "rule_anchor.py"),
        (native.DONE, fit.opening.DONE),
    )


def material(full=False):
    schedule = fit.opening.checked(full)
    valid = native.checked()
    original = native.replace(schedule, valid, DIAGNOSTICS)
    cohorts = []
    for j in range(2):
        examples = []
        for kind in DIAGNOSTICS:
            idx = native.SKILLS[kind]
            step = sorted(valid[kind])[j]
            examples += original[step][1][idx : idx + 2]
        cohorts.append(examples)
    train = [[tools, reason[:4]] for tools, reason in schedule]
    used = {tuple(p) for batch in train for group in batch for p, t in group}
    excluded = {tuple(p) for group in cohorts for p, t in group}
    if len(excluded) != 8 or used & excluded:
        raise ValueError("Repeated anchor or contamination")
    return train, cohorts


def config():
    _, info = m.layer_trial.file_info(MODEL)
    return {
        "version": 1,
        "model": info["sha256"],
        "native": digest(read(native.DONE)),
        "lessons": digest(read(fit.opening.DONE)),
        "sites": SITES,
        "seed": m.SEED,
        "rate": fit.RATE,
        "parameters": fit.PARAMETERS,
        "projection_seed": SEED,
        "rank": fit.TOTAL // len(SITES),
        "arms": list(ARMS),
    }


def unique(group):
    """Each trie edge denotes one distinct causal position."""
    transitions = {}
    rows = []
    for i, (p, t) in enumerate(group):
        if len(p) < 2 or len(t) < 2 or t[-1] != 2 or 2 in t[:-1]:
            raise ValueError("Unfinished native example")
        prefix = 0
        for j, token in enumerate(p + t[:-1]):
            key = prefix, token
            if key not in transitions:
                rows.append((i, j))
                transitions[key] = len(rows)
            prefix = transitions[key]
    return rows


def project(a, q):
    if (
        q.ndim != 2
        or a.ndim != 2
        or a.shape[1] != q.shape[0]
        or q.shape[1] >= q.shape[0]
    ):
        raise ValueError("Unexpected projection")
    return a - ((a @ q) @ q.T)


def constrain(bases):
    import torch

    @torch.no_grad()
    def enforce(params):
        for (a, _), q in zip(params, bases, strict=True):
            a.copy_(project(a, q))

    return enforce


def basis(x):
    import torch

    if x.ndim != 2 or not 0 < len(x) < x.shape[1]:
        raise ValueError("Invalid activation sample")
    y = torch.nn.functional.normalize(x.float(), dim=1)
    q, _ = torch.linalg.qr(y.T, mode="reduced")
    # Check the full span, including repeated or nearly dependent columns.
    residual = project(y, q).norm(dim=1).max().item()
    orth = (q.T @ q - torch.eye(len(y), device=x.device)).abs().max().item()
    if not 0 <= max(residual, orth) < 1e-3 or not math.isfinite(residual + orth):
        raise ValueError("Unstable projection")
    return q, [residual, orth]


def collect(engine, batch, group, *, sites=SITES):
    import torch

    layers = m.base.core.layers_of(engine)
    idx = tuple(torch.tensor(unique(group), device=batch[0].device).T)
    states = {}

    def record(i):
        def hook(module, args):
            states[i] = args[0][idx].clone()

        return hook

    with torch.no_grad(), ExitStack() as stack:
        for i in sites:
            stack.enter_context(
                layers[i].mlp.down_proj.register_forward_pre_hook(record(i))
            )
        m.base.core.backbone_of(engine)(input_ids=batch[0], use_cache=False)
    if set(states) != set(sites):
        raise ValueError("Missing activations")
    space, errors = [], []
    for i in sites:
        q, measure = basis(states.pop(i))
        errors.append(measure)
        space.append(q)
        print("Verified basis", i, q.shape[1], round(measure[0], 7), flush=True)
    return space, errors


def observe(engine, batches):
    import torch
    import torch.nn.functional as F

    result = []
    with torch.no_grad():
        for b in batches:
            inputs, (rows, pos, labels) = b
            h = m.base.core.backbone_of(engine)(
                input_ids=inputs, use_cache=False
            ).last_hidden_state[rows, pos]
            for i in range(4):
                guesses = []
                losses = []
                values = h[rows == i]
                target = labels[rows == i]
                for j in range(0, len(target), 128):
                    scores = engine.model.lm_head(values[j : j + 128]).float()
                    guesses += scores.argmax(dim=1).tolist()
                    losses += F.cross_entropy(
                        scores, target[j : j + 128], reduction="none"
                    ).tolist()
                result.append((guesses, losses))
    return result


def comparison(baseline, changed):
    if len(baseline) != 8:
        raise ValueError("Need both panels")
    data = []
    for (a, x), (b, y) in zip(baseline, changed, strict=True):
        if len(a) != len(x) or len(b) != len(y) or not a:
            raise ValueError("Misaligned trajectory")
        data.append(
            [len(a), sum(p != q for p, q in zip(a, b, strict=True)), sum(x), sum(y)]
        )
    return data


def validate(data, errors, n):
    if set(data) != set(ARMS) or len(errors) != len(SITES) or not 0 < n < m.WIDTH:
        raise ValueError("Incomplete study")
    if any(len(pair) != 2 or not all(0 <= v < 1e-3 for v in pair) for pair in errors):
        raise ValueError("Invalid span check")
    if len({d["sha256"] for d in data.values()}) != len(data):
        raise ValueError("Duplicate adapters")
    for d in data.values():
        if (
            len(d["predictions"]) != 8
            or len(d["losses"]) != fit.lessons.STEPS
            or any(
                len(v) != 2 or not all(0 <= s < math.inf for s in v)
                for v in d["losses"]
            )
            or any(
                not (
                    0 <= k <= total
                    and total > 0
                    and 0 <= a < math.inf
                    and 0 <= b < math.inf
                )
                for total, k, a, b in d["predictions"]
            )
            or not 2 * fit.PARAMETERS < d["bytes"] < 2 * fit.PARAMETERS + 65536
        ):
            raise ValueError("Invalid fit")


def checked():
    doc = read(DONE)
    payload = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(payload):
        raise ValueError("Changed protection study")
    files = payload["files"]
    validate(files, payload["errors"], payload["positions"])
    for arm, rec in files.items():
        if (
            checksum(path(arm)) != rec["sha256"]
            or path(arm).stat().st_size != rec["bytes"]
        ):
            raise ValueError("Changed file")
    return files


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    src, _ = m.layer_trial.file_info(MODEL)
    cfg = config()
    train, groups = material(True)
    gg = m.base.tensors.library()
    engine, _ = m.load_deployed(gg, m.base.decode(gg, src, cfg["model"]))
    fp = m.base.fingerprint(engine.model)
    batches = [
        m.nt.transfer.batch(group, engine.tok.pad_token_id, "cuda") for group in groups
    ]
    before = observe(engine, batches)
    space, errors = collect(engine, batches[0], groups[0])
    rng = torch.Generator().manual_seed(SEED)
    shuffled = [
        q[torch.randperm(len(q), generator=rng, device="cpu").to(q.device)]
        for q in space
    ]
    ROOT.mkdir(exist_ok=True, parents=True)
    files = {}
    plain = None
    for arm in ARMS:
        print("Fitting", arm, flush=True)
        if arm == "after":
            weights = [
                (project(a.float(), q).half(), b)
                for (a, b), q in zip(plain, space, strict=True)
            ]
            losses = files["plain"]["losses"]
        else:
            sub = {"plain": None, "during": space, "shuffled": shuffled}[arm]
            weights, losses = fit.train(
                engine, SITES, train, constrain=constrain(sub) if sub else None
            )
        if arm == "plain":
            plain = weights
        with fit.attach(engine, SITES, weights):
            active = observe(engine, batches)
        loaded = fit.down_lora.export(
            gg, path(arm), weights, layers=SITES, alpha=2 * cfg["rank"]
        )
        with fit.attach(engine, SITES, loaded):
            if active != observe(engine, batches) or active == before:
                raise ValueError("Inactive or altered reload")
        if before != observe(engine, batches):
            raise ValueError("Rollback failed")
        files[arm] = {
            "sha256": checksum(path(arm)),
            "bytes": path(arm).stat().st_size,
            "losses": losses,
            "predictions": comparison(before, active),
        }
        print("Reloaded", arm, [r[1] for r in files[arm]["predictions"]], flush=True)
    if (
        fp != m.base.fingerprint(engine.model)
        or checksum(src) != cfg["model"]
        or cfg != config()
    ):
        raise ValueError("Changed source")
    payload = {"files": files, "errors": errors, "positions": len(unique(groups[0]))}
    validate(files, errors, payload["positions"])
    write(DONE, {"config": cfg, "data": payload, "digest": digest(payload)})
    checked()


if __name__ == "__main__":
    run()
