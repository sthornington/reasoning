"""Fit two competing first-token rows to teacher decisions on matched evidence."""

import math
from contextlib import contextmanager

import capacity_lessons as lessons
import channel_vote as vote
import verb_boundary as boundary
from inquiry import write
from skills_probe import digest
from width_study import read

m, j = vote.m, vote.j
TOKENS = "4ed7d93a31b1f61234664acfa0bb7ed955357757d25d03f067531dc78b10e69e"
SELECT = [v[0] for v in boundary.VERBS.values()]
METHODS = ("matched", "pooled", "reversed")
RIDGE = 0.005
MARGIN = 4.0
TABLE = "token_embd.weight"


def key(n, method):
    k = f"verb-{n}-{method}"
    if k not in m.VERBS:
        raise ValueError("Unknown verb fit")
    return k


def marker(n):
    if n not in vote.slots.SIZES:
        raise ValueError("Unknown width")
    return boundary.ROOT / f"fit-{n}.json"


def job(n):
    from campaign import Work

    return Work(
        f"verb-rows-{n}",
        marker(n),
        ("./torch-run", "verb_rows.py", str(n)),
        (vote.slots.done(n), m.runtime.DONE),
    )


def config(n):
    base = vote.slots.checked(n)["files"][vote.sources(n)[0]]
    if digest(lessons.examples()) != lessons.LESSONS or SELECT != [19267, 1488]:
        raise ValueError("Changed training cases or command tokens")
    return {
        "width": n,
        "version": 1,
        "tokens": TOKENS,
        "lessons": lessons.LESSONS,
        "file": base["sha256"],
        "shape": {k: base[k] for k in ("widths", "parameters", "bytes")},
        "indices": SELECT,
        "methods": list(METHODS),
        "penalty": RIDGE,
        "margin": MARGIN,
    }


def targets(logits, starts, n=12, select=SELECT):
    """Hold the unedited vocabulary fixed and compete with its strongest alternative."""
    import torch

    if len(starts) < 3 * n or len(select) != 2 or select[0] == select[1]:
        raise ValueError("Need three matched states per question")
    y = logits.new_zeros(len(logits), 2)
    for i, token in enumerate(select):
        loc = starts[(i + 1) * n : (i + 2) * n]
        x = logits[loc].clone()
        own = x[:, token].clone()
        x[:, token] = -torch.inf
        y[loc, i] = (MARGIN + x.max(-1).values - own).clamp_min(0)
    pooled = y.clone()
    swapped = y.clone()
    states = starts[: 3 * n]
    values = y[states].reshape(3, n, 2)
    pooled[states] = values.mean(0).repeat(3, 1)
    swapped[states] = values[[0, 2, 1]].reshape(-1, 2)
    return dict(zip(METHODS, (y, pooled, swapped), strict=True))


def solve(hidden, changes):
    import torch

    x = hidden.double()
    gram = x @ x.T
    gram.diagonal().add_(RIDGE * gram.diagonal().mean())
    rhs = torch.cat([changes[k] for k in METHODS], dim=1).double()
    rows = (x.T @ torch.linalg.solve(gram, rhs)).T.float()
    if not torch.isfinite(rows).all():
        raise ValueError("Nonfinite changes")
    return dict(zip(METHODS, rows.split(2), strict=True))


def activations(body, head, panel, *, count=60):
    import torch

    (ids, (batch, col)), tokens, lengths = panel
    states = []
    for pos in range(0, len(ids), 12):
        take = (batch >= pos) & (batch < pos + 12)
        states.append(
            j.x.forward(body, (ids[pos : pos + 12], (batch[take] - pos, col[take])))
        )
    x = torch.cat(states)
    starts = torch.tensor(lengths, device=x.device).cumsum(0)
    starts = starts.new_tensor([0, *starts[:-1].tolist()])
    labels = tokens[starts]
    if (
        len(labels) != count
        or labels[12:36].tolist() != [SELECT[0]] * 12 + [SELECT[1]] * 12
        or set(labels[:12].tolist()) != {57445, 14089}
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Misaligned teacher tokens")
    return x, starts, labels


def metrics(logits, labels):
    import torch

    if not torch.isfinite(logits).all():
        raise ValueError("Invalid projections")
    hits = logits.argmax(1) == labels
    return [
        *(int(hits[i : i + 12].sum()) for i in (0, 12, 24, 36, 48)),
        int((hits[12:24] & hits[24:36]).sum()),
        int((hits[:12] & hits[12:24] & hits[24:36]).sum()),
    ]


@contextmanager
def change(weight, rows):
    previous = weight[SELECT].clone()
    try:
        weight[SELECT] = rows
        yield
    finally:
        weight[SELECT] = previous


def table(gg, k):
    entries = vote.repair.tensors(gg, k)
    t = entries[TABLE]
    if (
        "output.weight" in entries
        or int(t.tensor_type) != 14
        or t.data.size != 131072 * 2520
    ):
        raise ValueError("Expected tied Q6_K table")
    return t


def export(gg, cfg, k, value):
    import torch

    from ffn_residual import pack

    base = vote.sources(cfg["width"])[0]
    t = table(gg, base)
    old = t.data.reshape(131072, -1)[SELECT]
    replacement = pack(value.cpu().contiguous().numpy(), kind=14)
    if replacement.shape != old.shape or not (old != replacement).any(1).all():
        raise ValueError("Both rows must change")
    chunks = {
        int(t.data_offset) + token * 2520: row.tobytes()
        for token, row in zip(SELECT, replacement, strict=True)
    }
    sha = vote.slots.transfer.write_file(m.path(base), m.path(k), chunks)
    after = table(gg, k)
    stored = after.data.reshape(131072, -1)[SELECT]
    if (
        after.data_offset != t.data_offset
        or stored.tobytes() != replacement.tobytes()
        or m.path(k).stat().st_size != cfg["shape"]["bytes"]
    ):
        raise ValueError("Packed row changed")
    rows = torch.from_numpy(gg.dequantize(stored, after.tensor_type)).to(value)
    return {**cfg["shape"], "sha256": sha, "changed": int((old != stored).sum())}, rows


def experiment(engine, gg, cfg):
    import torch

    import transfer

    n = cfg["width"]
    rows = lessons.examples()
    if (
        digest([[transfer.encode(engine.tok, r) for r in group] for group in rows])
        != TOKENS
    ):
        raise ValueError("Incorrect request encoding")
    train, check = [lessons.payload(engine.tok, group, "cuda") for group in rows]
    body = j.t.core.backbone_of(engine)
    head = engine.model.lm_head
    if head.weight is not body.embed_tokens.weight or head.bias is not None:
        raise ValueError("Need tied input and output rows")
    with j.t.rollback(engine):
        base = vote.sources(n)[0]
        j.t.core.restore(engine, m.decode(gg, base))
        old = head.weight[SELECT].clone()
        t = table(gg, base)
        decoded = gg.dequantize(t.data.reshape(131072, -1)[SELECT], t.tensor_type)
        if not torch.equal(old, torch.from_numpy(decoded).to(old)):
            raise ValueError("Packed source differs from model")
        train_x, starts, _ = activations(body, head, train)
        logits = torch.cat([head(z).float() for z in train_x.split(64)])
        updates = solve(train_x, targets(logits, starts))
        del logits
        # Freeze every fit before extracting the separate evaluation states.
        files = {}
        choices = {}
        for method in METHODS:
            k = key(n, method)
            files[k], values = export(gg, cfg, k, old.float() + updates[method])
            choices[k] = values.to(old)
            print("Reloaded", k, flush=True)
        test, positions, gold = activations(body, head, check)
        x = test[positions]
        original = head(x).float()
        baseline = metrics(original, gold)
        for k, edited in choices.items():
            with change(head.weight, edited):
                predicted = head(x).float()
                actual = head(activations(body, head, check)[0][positions]).float()
                files[k].update(
                    output=metrics(predicted, gold),
                    tied=metrics(actual, gold),
                    disagreement=int((predicted.argmax(1) != actual.argmax(1)).sum()),
                    norm=float((edited.float() - old.float()).norm()),
                )
            if not torch.equal(head.weight[SELECT], old):
                raise ValueError("Could not restore original rows")
        if not torch.equal(activations(body, head, check)[0], test) or not torch.equal(
            head(x).float(), original
        ):
            raise ValueError("Original output changed")
        return {"baseline": baseline, "files": files}


def validate(cfg, data):
    n = cfg["width"]
    files = data["files"]
    seen = {cfg["file"]}
    if set(files) != {key(n, k) for k in METHODS}:
        raise ValueError("Missing matched or control file")
    for v in files.values():
        if (
            any(v[field] != value for field, value in cfg["shape"].items())
            or not 0 < v["changed"] <= 5040
            or not 0 < v["norm"] < math.inf
            or not 0 <= v["disagreement"] <= 60
            or v["sha256"] in seen
            or len(v["sha256"]) != 64
        ):
            raise ValueError("Invalid tied edit")
        seen.add(v["sha256"])
        for a in (data["baseline"], v["output"], v["tied"]):
            if (
                len(a) != 7
                or not all(type(x) is int and 0 <= x <= 12 for x in a)
                or a[5] > min(a[1:3])
                or a[6] > min(a[5], a[0])
            ):
                raise ValueError("Invalid paired decisions")


def checked(n):
    cfg = config(n)
    doc = read(marker(n))
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed tied experiment")
    validate(cfg, doc["data"])
    return doc["data"]


def run(n):
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg = config(n)

    def verify():
        if m.checksum(m.path(vote.sources(n)[0])) != cfg["file"]:
            raise ValueError("Wrong parent")

    verify()
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg, cfg)
    verify()
    if cfg != config(n) or any(
        m.checksum(m.path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Weight readback failed")
    validate(cfg, data)
    write(marker(n), {"config": cfg, "data": data, "digest": digest(data)})
    checked(n)


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]))
