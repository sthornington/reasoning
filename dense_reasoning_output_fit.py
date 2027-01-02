"""Fit and verify final-projection columns against complete teacher responses."""

import math
from functools import cache
from pathlib import Path

import dense_reasoning_tokens as tokens
import dense_reasoning_write as edit
from binding_portable import checksum
from width_study import read

b, r = tokens.b, tokens.r
SCRIPT = Path(__file__)
SITE = r.DEPTH - 1
FIT, SHUFFLE, RANDOM, WORDS = ARMS = ("complete", "shuffled", "random", "content")
BATCH = 12
ROUNDS = 4
TARGET = 2.5
ROOT = r.ROOT / "last-projection"
DONE = ROOT / "fit.json"


def location(arm):
    if arm not in ARMS:
        raise ValueError("Invalid output edit")
    return ROOT / (arm + ".bf16")


@cache
def config():
    r.checked()
    if {key for _, key, _ in tokens.examples()} - set(r.p.all_requests(r.q.panel())):
        raise ValueError("Unrecognized training example")
    return {
        "scripts": [checksum(k) for k in (SCRIPT, edit.SCRIPT, tokens.SCRIPT)],
        "ranks": read(r.DONE)["digest"],
        "source": r.config(),
        "site": SITE,
        "batch": BATCH,
        "arms": list(ARMS),
        "rows": [b.digest(tokens.examples(v)) for v in (False, True)],
    }


def orders(device):
    import numpy as np
    import torch

    raw = np.fromfile(r.SCORES, dtype="<f4").reshape(2, r.DEPTH, r.WIDTH)
    ranked = r.ranks(torch.from_numpy(raw))
    return {
        arm: ranked["random" if arm == RANDOM else "sensitive"][SITE, : r.ACTIVE].to(
            device
        )
        for arm in ARMS
    }


def stream(model, tok, items, groups):
    """Capture inputs and pre-normalization residuals on answer steps, including EOS."""
    import torch

    projection = model.layers[SITE].mlp.down_proj
    device = projection.weight.device
    rows, hidden, targets = [], [], []
    grams = {
        key: torch.zeros((len(ids), len(ids)), device=device)
        for key, ids in groups.items()
    }

    def features(module, inputs):
        x = inputs[0]
        rows.append(x[select].clone())
        for key, ids in groups.items():
            live = x.index_select(2, ids)[mask.bool()].float()
            grams[key].addmm_(live.T, live)

    def residual(module, inputs):
        hidden.append(inputs[0][select].clone())

    hooks = (
        projection.register_forward_pre_hook(features),
        model.norm.register_forward_pre_hook(residual),
    )
    try:
        with torch.no_grad():
            for i in range(0, len(items), BATCH):
                ids, mask, y = tokens.batch(items[i : i + BATCH], tok, device)
                select = y >= 0
                targets.append(y[select])
                actual = model(
                    input_ids=ids, attention_mask=mask, use_cache=False
                ).last_hidden_state[select]
                if not torch.equal(model.norm.forward(hidden[-1]), actual):
                    raise ValueError("Final state not reproduced")
    finally:
        for handle in hooks:
            handle.remove()
    x, h, y = map(torch.cat, (rows, hidden, targets))
    if (
        x.shape != (744, r.WIDTH)
        or h.shape != (744, projection.weight.shape[0])
        or len(y) != len(x)
        or (y == tok.eos_token_id).sum() != 336
    ):
        raise ValueError("Incorrect response trace shape")
    return x.float(), h.float(), y, grams


def derivative(h, direction, epsilon):
    """Gradient of a logit difference through the final RMS normalization."""
    v = h.square().mean(1, keepdim=True) + epsilon
    return (direction - h * (h * direction).mean(1, keepdim=True) / v) * v.rsqrt()


def losses(h, y, weight, norm):
    import torch

    pred = norm(h.to(weight.dtype))
    values = []
    for rows, labels in zip(pred.split(96), y.split(96), strict=True):
        logits = (rows @ weight.T).float()
        chosen = logits.gather(1, labels[:, None]).flatten()
        logits.scatter_(1, labels[:, None], -torch.inf)
        best, rival = logits.max(1)
        values.append((chosen - best, rival))
    gap, rival = (torch.cat(x) for x in zip(*values, strict=True))
    axis = (
        weight.index_select(0, y).float() - weight.index_select(0, rival).float()
    ) * norm.weight.float()
    return gap, derivative(h, axis, norm.variance_epsilon)


def propose(trace, ids, gram, head, norm, stop, words=False):
    import torch

    x, h, y = trace
    a = x.index_select(1, ids)
    delta = torch.zeros((h.shape[1], len(ids)), device=a.device)
    for _ in range(ROUNDS):
        gap, g = losses(h + a @ delta.T, y, head, norm)
        ystep = (TARGET - gap).clamp(0, 6)
        if words:
            ystep[y == stop] = 0
        delta += edit.solution(a, g, gram, ystep)
    if not torch.isfinite(delta).all() or not delta.norm() > 0:
        raise ValueError("Unstable projection fit")
    return delta


def pieces(data, y, stop):
    return [int((data[mask] > 0).sum()) for mask in (y != stop, y == stop)]


def checked(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    if set(data) != {"arms", "base"} or set(data["arms"]) != set(ARMS):
        raise ValueError("Incomplete fit")

    def valid(row):
        return len(row) == 2 and all(
            type(x) is int and 0 <= x <= n for x, n in zip(row, (408, 336), strict=True)
        )

    if not valid(data["base"]):
        raise ValueError("Incorrect baseline")
    for arm in ARMS:
        entry = data["arms"][arm]
        if (
            set(entry) != {"norm", "columns", "training"}
            or not valid(entry["training"])
            or not 0 < entry["norm"] < 1e4
            or entry["columns"] != checksum(location(arm))
            or location(arm).stat().st_size != 3072 * r.ACTIVE * 2
        ):
            raise ValueError("Unaudited projection")
    return data


def columns(arm, device):
    import torch

    return (
        torch.frombuffer(bytearray(location(arm).read_bytes()), dtype=torch.bfloat16)
        .view(3072, r.ACTIVE)
        .to(device)
    )


def fit(engine):
    import torch

    if DONE.exists():
        return checked()
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    model = r.network(engine)
    head = engine.model.lm_head.weight
    if head is not model.embed_tokens.weight or len(model.layers) != SITE + 1:
        raise ValueError("Unexpected output model")
    weight = model.layers[SITE].mlp.down_proj.weight
    ids = orders(weight.device)
    tok = engine.tok
    stop = tok.eos_token_id
    x, h, y, grams = stream(
        model, tok, tokens.encoded(tok), {a: ids[a] for a in (FIT, RANDOM)}
    )
    sx, sh, sy, sham = stream(
        model, tok, tokens.encoded(tok, True), {SHUFFLE: ids[SHUFFLE]}
    )
    with torch.no_grad():
        orig = pieces(losses(h, y, head, model.norm)[0], y, stop)
        proposed = {}
        for arm in ARMS:
            trace = (sx, sh, sy) if arm == SHUFFLE else (x, h, y)
            gram = (
                sham[SHUFFLE]
                if arm == SHUFFLE
                else grams[RANDOM if arm == RANDOM else FIT]
            )
            proposed[arm] = propose(
                trace, ids[arm], gram, head, model.norm, stop, arm == WORDS
            )
        scale = min(
            proposed[FIT].norm().item(),
            *(
                edit.LIMIT * weight.index_select(1, index).float().norm().item()
                for index in ids.values()
            ),
        )
        updates = {}
        for arm in ARMS:
            base = weight.index_select(1, ids[arm]).float()
            d = proposed[arm]
            replacement = (base + d * (scale / d.norm())).bfloat16()
            change = replacement.float() - base
            strength = change.norm().item()
            if not math.isfinite(strength) or not 0.9 * scale < strength < 1.1 * scale:
                raise ValueError("Quantization changed edit strength")
            path = location(arm)
            payload = replacement.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            if path.exists() and path.read_bytes() != payload:
                raise ValueError("Unexpected previous fit")
            if not path.exists():
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(payload)
                tmp.replace(path)
            if not torch.equal(columns(arm, weight.device), replacement):
                raise ValueError("Changed saved output columns")
            approx = h + x.index_select(1, ids[arm]) @ change.T
            scores = pieces(losses(approx, y, head, model.norm)[0], y, stop)
            updates[arm] = {
                "norm": strength,
                "columns": checksum(path),
                "training": scores,
            }
            print(
                "Verified complete response fit",
                arm,
                strength,
                orig,
                scores,
                flush=True,
            )
    b.ref.STORE.save(DONE, cfg, {"base": orig, "arms": updates}, checked)
    return checked()


def job():
    from campaign import Work

    return Work("reasoning-output-fit", DONE, ("./torch-run", SCRIPT.name), (r.DONE,))


if __name__ == "__main__":
    import torch

    from route_revision import report_identifiers
    from rule_cross import signature

    with report_identifiers():
        torch.set_num_threads(3)
        if signature(b.SMALL) != b.SOURCES[b.SMALL]:
            raise ValueError("Changed source")
        engine = b.infer.Student(direct=True)
        engine.model.requires_grad_(False)
        fit(engine)
