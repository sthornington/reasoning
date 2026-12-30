"""Learn an interchangeable two-clue state. Only the original LoRA shapes are deployed."""

import math
import random
import sys
from pathlib import Path

import dense_contrast as base
import dense_partial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

q, r = base.q, base.r
START, SWAP, SELF, WRONG, ORACLE = "dual", "swap", "self", "mismatch", "solver"
ARMS = (START, SWAP, SELF, WRONG, ORACLE)
ROOT = t.ROOT / "edit"
SMOKE, READY = ROOT / "smoke.json", ROOT / "fits.json"
SEED = 4980131
RATE = 0.0005
AXIS_RATE = 0.003
STEPS = 32
END = [35, 6566, 1058]


def adapter(arm):
    if arm not in ARMS:
        raise ValueError("Unregistered fit")
    if arm == START:
        return t.b.source(t.ARM).adapter(t.K, t.ARM)
    return ROOT / (arm + ".gguf")


def basis(arm):
    if arm not in ARMS[1:]:
        raise ValueError("No learned axes")
    return adapter(arm).with_suffix(".pt")


def design(delta, arm):
    """Target prefixes cycle one way. Mismatch sends the donor the other way."""
    if delta not in (-1, 1) or arm not in ARMS[1:]:
        raise ValueError("Bad hybrid condition")
    goals = []
    donors = []
    for j in range(6):
        ending, prefix = divmod(j, 3)
        goal = (prefix + (0 if arm == SELF else delta)) % 3
        actual = (prefix - delta) % 3 if arm == WRONG else goal
        goals.append(3 * ending + goal)
        donors.append(3 * (1 - ending) + actual)
    return goals, donors


def program():
    rng = random.Random(SEED)
    out = []
    for sign in (1, -1):
        order = list(range(t.N // 6))
        rng.shuffle(order)
        out.extend((j, sign) for j in order)
    if len(out) != STEPS:
        raise ValueError("Wrong lesson count")
    return out


def rehearsal():
    train, _ = base.lessons()
    if len(train) != STEPS:
        raise ValueError("Different rehearsal schedule")
    return train


def config(training):
    return {
        "fit": checksum(Path(__file__)),
        "programs": [
            checksum(Path(m.__file__))
            for m in (base, r, q, q.fit, q.m, q.fit.down_lora)
        ],
        "registration": t.lock()["digest"],
        "tokens": read(t.INPUTS)["digest"],
        "teacher": read(t.TEACHER)["digest"] if training else None,
        "schedule": digest((program(), rehearsal())),
        "rank": t.RANK,
        "block": t.BLOCK,
        "seed": SEED,
        "rate": RATE,
        "subspace_rate": AXIS_RATE,
    }


def displacement(h, positions, donors, axes, noise=None):
    """Patch only the second half. The first six states have not seen either ending."""
    import torch

    dev = h.device
    recipients = torch.arange(6, 12, device=dev)
    src = torch.as_tensor(donors, device=dev)
    pos = torch.as_tensor(positions, device=dev)
    target = h[recipients, pos].float()
    source = h[src, pos[src]].float()
    shift = ((source - target) @ axes) @ axes.T
    if noise is not None:
        direction = torch.nn.functional.normalize(noise.float(), dim=-1)
        shift = direction * shift.norm(dim=-1, keepdim=True)
    patch = h.clone()
    patch[recipients, pos] = (target + shift).to(h.dtype)
    return patch, shift


def pairs(rows, goals, keep):
    if len(keep) != 6 or len(rows) != 6 or sorted(goals) != list(range(6)):
        raise ValueError("Expected a six-question block")
    examples = []
    owners = []
    for i, j in enumerate([*range(6), *goals]):
        x = rows[i % 6][0]
        target = rows[j][2] if keep[j] else [2]
        examples.append((x + END, target))
        owners.extend([int(keep[j]) / len(target)] * len(target))
    return examples, owners


def forward(engine, rows, axes, goals, donors, keep, noise=None):
    examples, weights = pairs(rows, goals, keep)
    positions = [z[1] for z in rows]
    batch = q.pack(engine, examples)
    measured = []

    def hook(module, args, out):
        h = out[0] if isinstance(out, tuple) else out
        patched, shift = displacement(h, positions, donors, axes, noise)
        measured.append(shift)
        return (patched, *out[1:]) if isinstance(out, tuple) else patched

    layer = q.core.layers_of(engine)[t.BLOCK]
    with layer.register_forward_hook(hook):
        scores = q.forward(engine, batch)
    (delta,) = measured
    return scores, batch[1], scores.new_tensor(weights), delta


def objective(engine, rows, axes, goals, donors, keep):
    import torch.nn.functional as F

    scores, (_, _, labels), weights, shift = forward(
        engine, rows, axes, goals, donors, keep
    )
    loss = (F.cross_entropy(scores, labels, reduction="none") * weights).sum() / max(
        1, 2 * sum(keep)
    )
    return loss, shift.detach().norm(dim=1).mean()


def review(engine, step):
    import torch.nn.functional as F

    for kind, group in zip(r.SLOTS, step, strict=True):
        batch = q.pack(engine, group)
        scores = q.forward(engine, batch)
        weights = scores.new_tensor(
            [v for _, y in group for v in q.fit.weights(y, kind == "puzzles")]
        )
        loss = (
            F.cross_entropy(scores, batch[1][2], reduction="none") * weights
        ).sum() / len(group)
        (loss / 8).backward()
        yield loss.item()


def orthogonal(matrix):
    import torch

    return torch.linalg.qr(matrix, mode="reduced")[0]


def train(engine, prior, arm, samples, valid, steps, smoke=False):
    import torch

    if len(samples) != t.N or len(valid) != t.N or not any(valid):
        raise ValueError("Expected fit items only")
    torch.manual_seed(SEED)
    params = [
        tuple(torch.nn.Parameter(z.float().clone().detach()) for z in pair)
        for pair in prior
    ]
    flat = [v for pair in params for v in pair]
    raw = torch.nn.Parameter(
        torch.randn(q.m.HIDDEN, t.RANK, device="cuda") / math.sqrt(q.m.HIDDEN)
    )
    opt = torch.optim.AdamW(
        [{"params": flat, "lr": RATE}, {"params": [raw], "lr": AXIS_RATE}],
        betas=(0.9, 0.98),
        weight_decay=0,
        fused=True,
    )
    history = []
    with torch.enable_grad(), q.fit.attach(engine, r.anchor.SITES, params):
        for n, ((index, direction), step) in enumerate(
            zip(program(), steps, strict=True), 1
        ):
            scale = min(1, n / 5) * (0.55 + 0.45 * math.cos(math.pi * n / STEPS))
            for group, rate in zip(opt.param_groups, (RATE, AXIS_RATE), strict=True):
                group["lr"] = rate * scale
            opt.zero_grad(set_to_none=True)
            goals, donors = design(direction, arm)
            start = index * 6
            keep = valid[start : start + 6]
            loss, norm = objective(
                engine, samples[start : start + 6], orthogonal(raw), goals, donors, keep
            )
            (loss * 0.75).backward()
            if smoke and (
                not raw.grad.isfinite().all()
                or raw.grad.norm().item() == 0
                or norm.item() == 0
            ):
                raise ValueError("No causal path through the edited component")
            row = [loss.item(), norm.item(), *review(engine, step)]
            if not all(math.isfinite(x) for x in row):
                raise ValueError("Nonfinite training")
            torch.nn.utils.clip_grad_norm_([*flat, raw], 1.0, error_if_nonfinite=True)
            opt.step()
            history.append(row)
            if n % 8 == 0:
                print("Fit", arm, n, *row, flush=True)
            if smoke:
                break
    return (
        [(a.detach().half(), b.detach().half()) for a, b in params],
        orthogonal(raw.detach()),
        history,
    )


def load():
    bank = t.lock()["data"]["student"]
    if (
        base.c.verify_source()["model"] != bank["model"]
        or checksum(adapter(START)) != bank["adapter"]
    ):
        raise ValueError("Different start")
    gg, engine = base.load_parent()
    prior = r.factors(gg, adapter(START), {"widths": [t.b.t.a.sizes(t.K)] * 26})
    return gg, engine, prior


def validate_basis(axes):
    import torch

    if axes.shape != (q.m.HIDDEN, t.RANK) or not torch.allclose(
        axes.T @ axes, torch.eye(t.RANK, device=axes.device), rtol=1e-5, atol=2e-5
    ):
        raise ValueError("Non-orthogonal intervention")


def replay(engine, params, axes, rows):
    import torch

    goal, donors = design(1, SWAP)
    with torch.no_grad(), q.fit.attach(engine, r.anchor.SITES, params):
        logits, _, _, shift = forward(engine, rows[:6], axes, goal, donors, [True] * 6)
        return logits, shift


def fitted(file=READY, smoke=False):
    doc = t.c.load(file, config(not smoke))
    if not 0 < doc["verified"] <= t.N:
        raise ValueError("Empty training set")
    methods = (SWAP,) if smoke else ARMS[1:4] if doc["verified"] == t.N else ARMS[1:]
    if set(doc["files"]) != set(methods):
        raise ValueError("Missing conditions")
    if not smoke and doc["verified"] != sum(t.teacher()[: t.N]):
        raise ValueError("Teacher coverage changed")
    for arm, item in doc["files"].items():
        m = "smoke" if smoke else arm
        a = ROOT / (m + ".gguf")
        if (
            checksum(a) != item["adapter"]
            or checksum(a.with_suffix(".pt")) != item["basis"]
            or a.stat().st_size != adapter(START).stat().st_size
        ):
            raise ValueError("Wrong export")
        if len(item["history"]) != (1 if smoke else STEPS) or any(
            len(row) != 4 or not all(math.isfinite(v) for v in row)
            for row in item["history"]
        ):
            raise ValueError("Incomplete fit")
    return doc


def fit(smoke=False):
    import torch

    dest = SMOKE if smoke else READY
    if dest.exists():
        return fitted(dest, smoke)
    ROOT.mkdir(exist_ok=True, parents=True)
    panel = t.study()
    cfg = config(not smoke)
    train_rows = panel[1][: t.N]
    valid = [True] * t.N if smoke else t.teacher(panel)[: t.N]
    methods = (SWAP,) if smoke else ARMS[1:4] if all(valid) else ARMS[1:]
    if not smoke:
        fitted(SMOKE, True)
    gg, engine, prior = load()
    fingerprint = q.m.base.fingerprint(engine.model)
    train_set = base.lessons(True)[0]
    if digest((program(), train_set)) != cfg["schedule"]:
        raise ValueError("Changed rehearsal inputs")
    if any(
        x[: len(seq)] == seq
        for step in train_set
        for g in step
        for x, _ in g
        for seq, _, _ in panel[1]
    ):
        raise ValueError("Partial problems included in rehearsal")
    result = {}
    for arm in methods:
        mask = [True] * t.N if arm == ORACLE else valid
        with torch.no_grad():
            params, axes, history = train(
                engine, prior, arm, train_rows, mask, train_set, smoke
            )
            validate_basis(axes)
            original = replay(engine, prior, axes, train_rows)
            expected = replay(engine, params, axes, train_rows)
            out = ROOT / "smoke.gguf" if smoke else adapter(arm)
            reloaded = q.fit.down_lora.export(
                gg, out, params, layers=r.anchor.SITES, alpha=8
            )
            state = out.with_suffix(".pt")
            torch.save(axes.cpu(), state)
            restored = torch.load(state, map_location="cuda", weights_only=True)
            if not torch.equal(axes, restored) or not all(
                torch.equal(a, z)
                for a, z in zip(
                    expected,
                    replay(engine, reloaded, restored, train_rows),
                    strict=True,
                )
            ):
                raise ValueError("Reload changed predictions")
            if not all(
                torch.equal(a, z)
                for a, z in zip(
                    original, replay(engine, prior, axes, train_rows), strict=True
                )
            ):
                raise ValueError("Rollback changed predictions")
            if torch.equal(expected[0], original[0]):
                raise ValueError("No adapter effect")
            result[arm] = {
                "adapter": checksum(out),
                "basis": checksum(state),
                "history": history,
            }
            print("Verified adapter", arm, "updates", len(history), flush=True)
    if (
        q.m.base.fingerprint(engine.model) != fingerprint
        or checksum(adapter(START)) != panel[2]["data"]["student"]["adapter"]
        or config(not smoke) != cfg
    ):
        raise ValueError("Changed initial student")
    t.c.save(
        dest, cfg, {"files": result, "verified": sum(valid)}, lambda x: fitted(x, smoke)
    )


def jobs():
    from campaign import Work

    yield Work(
        "partial-smoke",
        SMOKE,
        ("./torch-run", "dense_partial_fit.py", "smoke"),
        (t.LOCK, t.INPUTS),
    )
    yield Work(
        "partial-fit",
        READY,
        ("./torch-run", "dense_partial_fit.py", "train"),
        (SMOKE, t.TEACHER),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] not in ("smoke", "train"):
            raise ValueError("Unknown mode")
        fit(sys.argv[1] == "smoke")
