"""Rebuild native work on a physical depth cut before transferring tool and puzzle skills."""

import math
import random

import rule_anchor as anchor
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

fit, m, native = anchor.fit, anchor.m, anchor.native
BASE = "sequence4"
DONE = fit.marker(BASE, "stage")
ARMS = fit.FAMILIES["stage"]
HARD, SOFT, FREE, GUARD, SHAM = ARMS
STEPS = 43
SEED = 380216
MIX = 0.5


def schedule(full=False):
    transfer, reserved = anchor.material(full)
    accepted = native.checked()
    groups = native.replace(fit.opening.checked(), accepted, anchor.DIAGNOSTICS)
    training = []
    for name, count in zip(anchor.DIAGNOSTICS, (37, 6), strict=True):
        ix = native.SKILLS[name]
        rows = sorted(accepted[name])[2:]
        if len(rows) != count:
            raise ValueError("Changed paired curriculum")
        training.extend(groups[i][1][ix : ix + 2] for i in rows)
    random.Random(SEED).shuffle(training)
    excluded = {
        tuple(p) for step in [*transfer, reserved] for batch in step for p, _ in batch
    }
    selected = {tuple(p) for group in training for p, _ in group}
    if (
        len(selected) != 2 * STEPS
        or excluded & selected
        or sum(len(t) for group in training for _, t in group) != 35494
        or [len(anchor.unique(g)) for g in reserved] != [2464, 2162]
    ):
        raise ValueError("Unexpected trajectories or reused question")
    return training, transfer, reserved


def config():
    cfg = m.config(BASE)
    if anchor.config()["model"] != cfg["parent"]:
        raise ValueError("Wrong source student")
    return {
        "version": 1,
        "cut": cfg,
        "base": anchor.config(),
        "sites": m.checked(BASE)[0]["sites"]["spread"],
        "steps": STEPS,
        "mixture": MIX,
        "seed": SEED,
        "schedule": digest(schedule()),
        "arms": list(ARMS),
    }


def batch(engine, group):
    return m.nt.transfer.batch(group, engine.tok.pad_token_id, "cuda")


def states(engine, inputs):
    x, (ids, pos, _) = inputs
    body = m.base.core.backbone_of(engine)
    return body(input_ids=x, use_cache=False).last_hidden_state[ids, pos]


def objective(logits, labels, weight, teacher):
    """KL and exact-token likelihood. No gradient reaches the stable target."""
    import torch
    import torch.nn.functional as F

    if (
        logits.ndim != 2
        or labels.shape != weight.shape
        or labels.shape != (len(logits),)
    ):
        raise ValueError("Changed prediction positions")
    pred = F.log_softmax(logits.float(), dim=-1)
    hard = (F.nll_loss(pred, labels, reduction="none") * weight).sum()
    if teacher is None:
        return hard, hard, hard.new_zeros(())
    if logits.shape != teacher.shape:
        raise ValueError("Unmatched full vocabulary")
    with torch.no_grad():
        target = F.log_softmax(teacher.float(), dim=-1)
    soft = (
        F.kl_div(pred, target, log_target=True, reduction="none").sum(dim=-1) * weight
    ).sum()
    return (1 - MIX) * hard + MIX * soft, hard, soft


class Training:
    def __init__(self, engine, schedule):
        import torch

        self.teacher = []
        with torch.no_grad():
            for group in schedule:
                h = states(engine, batch(engine, group))
                self.teacher.append((digest(group), h.cpu()))
        print("Prepared frozen targets", len(self.teacher), flush=True)

    def update(self, engine, method, j, group):
        import torch

        key, hidden = self.teacher[j]
        if key != digest(group) or method not in (HARD, SOFT):
            raise ValueError("Unmatched teacher and lesson")
        inputs = batch(engine, group)
        features = states(engine, inputs)
        head = engine.model.lm_head
        labels = inputs[1][2]
        weight = features.new_tensor(
            [w / len(group) for _, t in group for w in fit.weights(t, True)],
            dtype=torch.float32,
        )
        with torch.no_grad():
            target = head(hidden.to(features.device)) if method == SOFT else None
        loss, hard, soft = objective(head(features), labels, weight, target)
        loss.backward()
        return [float(hard.detach()), float(soft.detach())]


def join(frozen, addition):
    """Two rank-four factors with identical multipliers become one rank-eight edit."""
    import torch

    result = []
    for (a, b), (c, d) in zip(frozen, addition, strict=True):
        if a.shape != c.shape or b.shape != d.shape or len(a) != b.shape[1]:
            raise ValueError("Unmatched correction")
        result.append((torch.cat((a, c)), torch.cat((b, d), dim=1)))
    return result


def size(name):
    if name not in ARMS:
        raise ValueError("Unknown stage")
    return fit.PARAMETERS * (1 if name in (HARD, SOFT) else 2)


def validate(data):
    files = data["files"]
    if (
        set(files) != set(ARMS)
        or len({v["sha256"] for v in files.values()}) != len(ARMS)
        or len(data["checks"]) != 16
        or any(len(v) != 2 or not all(0 <= x < 1e-3 for x in v) for v in data["checks"])
    ):
        raise ValueError("Incomplete correction or unstable basis")
    length = None
    for name in ARMS:
        v = files[name]
        steps = STEPS if name in (HARD, SOFT) else fit.lessons.STEPS
        if (
            v["parameters"] != size(name)
            or not 2 * size(name) < v["bytes"] < 2 * size(name) + 65536
            or len(v["losses"]) != steps
            or any(
                len(x) != 2 or not all(-1e-5 <= y < math.inf for y in x)
                for x in v["losses"]
            )
        ):
            raise ValueError("Incorrect fit cost")
        for key in ("intact", "soft"):
            rows = v[key]
            if length is None:
                length = [r[0] for r in rows]
            if len(rows) != 8 or [r[0] for r in rows] != length:
                raise ValueError("Unmatched native examples")
            for n, d, a, b in rows:
                if not (
                    0 <= d <= n and n > 0 and 0 <= a < math.inf and 0 <= b < math.inf
                ):
                    raise ValueError("Invalid diagnostics")
                if key == "soft" and name == SOFT and (d or a != b):
                    raise ValueError("Reference differs from itself")
        for a, b, c in zip(v["intact"], v["soft"], files[SOFT]["intact"], strict=True):
            if not abs(a[1] - b[1]) <= c[1] <= a[1] + b[1] or (a[2], a[3], b[2]) != (
                c[2],
                b[3],
                c[3],
            ):
                raise ValueError("Incompatible predictions")


def checked(path=DONE):
    doc = read(path)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed staged fit")
    validate(data)
    for arm, rec in data["files"].items():
        file = fit.path(BASE, arm)
        if file.stat().st_size != rec["bytes"] or checksum(file) != rec["sha256"]:
            raise ValueError("Different adapter")
    return data["files"]


def audit_strength():
    """Verify the shared first stage and compare just the deployed second updates."""
    import torch

    from rule_anchor_gain import size as norm

    checked()
    sites = config()["sites"]
    gg = m.base.tensors.library()
    first, sizes = {}, {}
    for arm in (SOFT, FREE, GUARD, SHAM):
        file = gg.GGUFReader(str(fit.path(BASE, arm)))
        book = {t.name: t.data for t in file.tensors}
        rank = 4 if arm == SOFT else 8
        if (
            len(book) != 2 * len(sites)
            or float(file.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 2 * rank
        ):
            raise ValueError("Wrong adapter scale or tensor count")
        sizes[arm] = []
        for site in sites:
            a, b = (
                torch.from_numpy(book[m.base.b.f.o.names(site)[2] + ext].copy())
                for ext in (".lora_a", ".lora_b")
            )
            if a.shape != (rank, m.WIDTH) or b.shape != (m.HIDDEN, rank):
                raise ValueError("Unexpected orientation")
            if arm == SOFT:
                first[site] = (a, b)
                continue
            x, y = first[site]
            if not torch.equal(a[:4], x) or not torch.equal(b[:, :4], y):
                raise ValueError("First stage was not frozen")
            sizes[arm].append(2 * norm((a[4:], b[:, 4:])))
    for control in (FREE, SHAM):
        x, y = sizes[GUARD], sizes[control]
        ratios = [a / b for a, b in zip(x, y, strict=True)]
        print(
            "Guard divided by",
            control,
            "overall",
            math.hypot(*x) / math.hypot(*y),
            "site range",
            min(ratios),
            max(ratios),
        )


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    cfg = config()
    train, transfer, reserved = schedule(True)
    if digest((train, transfer, reserved)) != cfg["schedule"]:
        raise ValueError("Rebuilt lessons changed")
    sites = cfg["sites"]
    engine, gg = m.rebuild(BASE, cfg["cut"])
    fp = m.base.fingerprint(engine.model)
    batches = [batch(engine, g) for g in reserved]
    intact = anchor.observe(engine, batches)
    study = Training(engine, train)
    files = {}
    observations = {}
    with m.reduced(engine, cfg["cut"]["keep"]):
        base = anchor.observe(engine, batches)

        def export(name, weights, losses):
            with fit.attach(engine, sites, weights):
                current = anchor.observe(engine, batches)
            if current == base or sum(
                v.numel() for pair in weights for v in pair
            ) != size(name):
                raise ValueError("Inactive or incorrect update")
            dest = fit.path(BASE, name)
            loaded = fit.down_lora.export(
                gg, dest, weights, layers=sites, alpha=2 * len(weights[0][0])
            )
            with fit.attach(engine, sites, loaded):
                if current != anchor.observe(engine, batches):
                    raise ValueError("Export changed predictions")
            if base != anchor.observe(engine, batches):
                raise ValueError("Removal did not restore the student")
            observations[name] = current
            files[name] = {
                "parameters": size(name),
                "bytes": dest.stat().st_size,
                "sha256": checksum(dest),
                "losses": losses,
                "intact": anchor.comparison(intact, current),
            }
            print("Verified", name, files[name]["bytes"], flush=True)
            return loaded

        for arm in (HARD, SOFT):
            print("Native fit", arm, flush=True)
            frozen = export(arm, *fit.train(engine, sites, train, study, arm))
        del study
        with fit.attach(engine, sites, frozen):
            space, checks = anchor.collect(engine, batches[0], reserved[0], sites=sites)
        rng = torch.Generator().manual_seed(SEED)
        sham = [
            q[torch.randperm(len(q), generator=rng, device="cpu").to(q.device)]
            for q in space
        ]
        for arm, constraint in ((FREE, None), (GUARD, space), (SHAM, sham)):
            print("Transfer", arm, flush=True)
            with fit.attach(engine, sites, frozen):
                update, losses = fit.train(
                    engine,
                    sites,
                    transfer,
                    constrain=None
                    if constraint is None
                    else anchor.constrain(constraint),
                )
            export(arm, join(frozen, update), losses)
        for arm in ARMS:
            files[arm]["soft"] = anchor.comparison(
                observations[SOFT], observations[arm]
            )
    if (
        fp != m.base.fingerprint(engine.model)
        or intact != anchor.observe(engine, batches)
        or config() != cfg
        or checksum(m.large.path(BASE)) != cfg["cut"]["model"]
    ):
        raise ValueError("Base model or inputs changed")
    data = {"files": files, "checks": checks}
    validate(data)
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified staged transfer", flush=True)


if __name__ == "__main__":
    run()
