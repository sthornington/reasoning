"""Read out operand and answer units from individual prompts at three positions."""

import random
import re
from collections import Counter

import digit_route as d
import trained_order
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, r, b = d.s, d.r, d.b
ROOT = r.ROOT / "read"
DONE = ROOT / "read.json"
TRAIN = ROOT / "calibration.safetensors"
SEEDS = (185064, 185065, 185066, 185067)
DEPTHS = (3, 5, 4, 6)
POSITIONS = ("question", "work", "prefix")
SPLIT = 400
ALPHA = 0.10
SITES = tuple(d.SITES)
PINNED = "2d9638523f801629d2aef7a4a027e16d1c7e088a6c946ac1a3214638bf778988"


def cases(seeds=SEEDS, depths=DEPTHS):
    rows = []
    for seed, depth in zip(seeds, depths, strict=True):
        rng = random.Random(seed)
        for fn in (d.subtract, d.add):
            pairs = [
                fn(rng, x if fn == d.subtract or x else 10, y, depth)
                for x in range(0, 10, 2)
                for y in range(10)
            ]
            rng.shuffle(pairs)
            rows.extend(row for pair in pairs for row in pair)
    return rows


def labels(rows):
    return [(int(re.findall(r"\d+", q)[-1]) % 10, int(a) % 10) for q, _, a in rows]


def verify(rows):
    if len(rows) != 2 * SPLIT:
        raise ValueError("Missing split")
    d.check_overlap(d.panel() + rows)
    for i in range(0, len(rows), 100):
        if Counter(labels(rows[i : i + 100])) != Counter(
            (x, y) for x in range(10) for y in range(10)
        ):
            raise ValueError("Unbalanced digits")
    for j in range(0, len(rows), 2):
        if int(rows[j + 1][-1]) - int(rows[j][-1]) != 1:
            raise ValueError("Wrong arithmetic contrast")


def material(tok, rows=None):
    if rows is None:
        rows = cases()
    verify(rows)
    digits = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
    if len({tuple(v) for v in digits}) != 10 or any(len(v) != 1 for v in digits):
        raise ValueError("Expected digit tokens")
    space = tok.encode(" ", add_special_tokens=False)
    result = []
    for (q, work, a), (_, y) in zip(
        s.lessons.encode(tok, rows), labels(rows), strict=True
    ):
        if a[-2:-1] != digits[y] or a[:1] != space or len(a) < 4:
            raise ValueError("Different answer format")
        # The final answer digit and end marker never enter the batch.
        p = q + work + s.END[:1] + space
        x = p + a[1:-2]
        result.append((x, (len(q) - 1, len(p) - 1, len(x) - 1), a[-2]))
    return result


@trained_order.source_snapshot()
def config():
    receipt = d.read(d.DONE)
    if (
        receipt["digest"] != digest(receipt["data"])
        or receipt["config"]["sites"] != list(SITES)
        or receipt["config"]["source"] != r.config()
    ):
        raise ValueError("Changed reference intervention")
    d.validate(receipt["data"])
    return {
        "version": 1,
        "reference": receipt["digest"],
        "model": receipt["config"]["source"],
        "data": digest(cases()),
        "tokens": PINNED,
        "sites": list(SITES),
        "positions": list(POSITIONS),
        "ridge": ALPHA,
    }


def decode(train, targets, test):
    """Multioutput ridge with a free intercept. Targets enter only on calibration data."""
    import torch

    if len(train) != len(targets):
        raise ValueError("Missing calibration row")
    center = train.float().mean(0)
    x = train.float() - center
    gram = x @ x.T
    strength = ALPHA * gram.diagonal().mean()
    if not torch.isfinite(strength) or strength <= 0:
        raise ValueError("Degenerate features")
    gram.diagonal().add_(strength)
    mean = targets.float().mean(0)
    coef = torch.linalg.solve(gram, targets.float() - mean)
    return ((test.float() - center) @ x.T) @ coef + mean


def accuracy(pred, gold):
    """Counts per split and task. A pair requires both predictions to be exact."""
    if len(pred) != SPLIT or len(gold) != SPLIT:
        raise ValueError("Unexpected predictions")
    hits = [int(p == g) for p, g in zip(pred, gold, strict=True)]
    return [
        [
            sum(hits[i : i + 100]),
            sum(hits[j] * hits[j + 1] for j in range(i, i + 100, 2)),
        ]
        for i in range(0, SPLIT, 100)
    ]


def probe(x, ordered_labels):
    import torch
    import torch.nn.functional as F

    labels_train = ordered_labels[:SPLIT]
    rng = random.Random(SEEDS[0])
    null = rng.sample([y for _, y in labels_train], SPLIT)
    y = F.one_hot(
        torch.tensor(
            [[a, b, n] for (a, b), n in zip(labels_train, null, strict=True)],
            device=x.device,
        ),
        10,
    ).flatten(1)
    raw = decode(x[:SPLIT], y, x[SPLIT:])
    if not torch.isfinite(raw).all():
        raise ValueError("Nonfinite decoder")
    pred = raw.view(SPLIT, 3, 10).argmax(2).T.tolist()
    return {
        k: accuracy(p, [row[int(k != "input")] for row in ordered_labels[SPLIT:]])
        for k, p in zip(("input", "answer", "shuffled"), pred, strict=True)
    }


def collect(engine, rows, wide):
    import torch

    layers = s.n.base.core.layers_of(engine)
    features = [[] for _ in layers]
    donor = {i: [] for i in SITES}
    answers = []
    handles = []

    def hook(i):
        def capture(module, args, out):
            features[i].append(args[0][index[:, None], positions].clone())
            if wide and start < SPLIT and i in donor:
                donor[i].append(out[index, positions[:, -1]].clone())

        return capture

    try:
        for i, layer in enumerate(layers):
            handles.append(layer.mlp.down_proj.register_forward_hook(hook(i)))
        for start in range(0, len(rows), 16):
            group = rows[start : start + 16]
            batch = s.n.transfer.batch(
                [(x, [2]) for x, _, _ in group], engine.tok.pad_token_id, "cuda"
            )
            index = torch.arange(len(group), device="cuda")
            positions = torch.tensor([p for _, p, _ in group], device="cuda")
            logits, _ = s.n.forward(engine, batch)
            answers.extend(logits.argmax(1).tolist())
    finally:
        for h in handles:
            h.remove()
    lab = labels(cases())
    data = {
        "natural": accuracy(answers[SPLIT:], [a for _, _, a in rows[SPLIT:]]),
        "layers": [],
    }
    saved = {}
    for i, layer in enumerate(features):
        x = torch.cat(layer)
        data["layers"].append({p: probe(x[:, j], lab) for j, p in enumerate(POSITIONS)})
        if i in SITES:
            if wide:
                saved[f"donor.{i}"] = torch.cat(donor[i]).contiguous().cpu()
            else:
                saved[f"states.{i}"] = x[:SPLIT].contiguous().cpu()
    return data, saved


def validate(data):
    for width in ("wide", "small"):
        result = data[width]
        if len(result["layers"]) != r.N:
            raise ValueError("Missing layers")
        values = [result["natural"]]
        for row in result["layers"]:
            for p in POSITIONS:
                values.extend(row[p][key] for key in ("input", "answer", "shuffled"))
        for v in values:
            if len(v) != 4 or any(
                not (0 <= a <= 100 and max(0, a - 50) <= p <= a // 2) for a, p in v
            ):
                raise ValueError("Invalid counts")


def checked():
    doc = read(DONE)
    data = doc["data"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or checksum(TRAIN) != data["sha256"]
    ):
        raise ValueError("Changed decoder run")
    validate(data)
    return data


def run():
    import torch
    from safetensors.torch import save_file

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    origin = cfg["model"]
    with torch.no_grad(), s.card_focus.deployed(s.n.SOURCE) as (engine, g):
        rows = material(engine.tok)
        if digest(rows) != PINNED:
            raise ValueError("Changed training tokens")
        with s.d.install(engine, b.donor(g)):
            wide, outputs = collect(engine, rows, True)
        print("Wide probes finished", wide["natural"], flush=True)
    del engine
    torch.cuda.empty_cache()
    with torch.no_grad(), b.narrow(origin["origin"]) as (engine, g):
        if material(engine.tok) != rows:
            raise ValueError("Different recipient tokens")
        parent = b.load_adapter(g, r.n.path(r.PARENT), origin["parent"], b.fold.WIDTH)
        with s.d.install(engine, parent):
            small, states = collect(engine, rows, False)
        print("Small probes finished", small["natural"], flush=True)
    if cfg != config():
        raise ValueError("Reference changed")
    save_file({**states, **outputs}, str(TRAIN))
    data = {"wide": wide, "small": small, "sha256": checksum(TRAIN)}
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})


def job():
    from campaign import Work

    return Work("read-own-digits", DONE, ("./torch-run", "digit_read.py"), (d.DONE,))


if __name__ == "__main__":
    run()
