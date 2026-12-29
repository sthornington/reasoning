"""Distill the first action from identical evidence under different wording."""

import math

import verb_four_trial as trial
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s = trial.s
r = s.r
ROOT = s.ROOT / "style"
DONE = ROOT / "fit.json"
METHODS = ("paired", "ridge", "shuffled")
N = 24
TARGETS = ((4.0, -3.0), (4.0, -3.0), (-3.0, 4.0), (-3.0, -3.0))
MULTIPLIER = 2.0


def styles(q):
    name = q["name"]
    op = "at least" if q["above"] else "less than"
    return (
        q["q"],
        f"Check the sampling month for {name}. Was that month's global peak earthquake magnitude {op} 7.0?",
        f"Did the world's strongest earthquake measure {op} 7.0 in the month listed for exhibit {name}?",
        f"Look up {name} in the exhibits. In its sample month, was the highest earthquake magnitude worldwide {op} 7.0?",
    )


def lessons():
    import card_order_fit as cards

    cat = read(cards.e.SNAPSHOT)
    sources = cards.lessons()
    groups = [[], []]
    for i, (q, others, wrong, commands) in enumerate(sources):
        if (
            sources[i ^ 1][0]["name"] != q["name"]
            or q["above"] != (i % 2 == 0)
            or q["name"] in others
            or wrong == q["month"]
        ):
            raise ValueError("Changed verified trajectory")
        for state, (has, seen, label) in enumerate(
            (
                (False, q["month"], 0),
                (False, wrong, 0),
                (True, wrong, 1),
                (True, q["month"], 2),
            )
        ):
            shown = [q["name"] if has else others[0], others[1]]
            if (i // 2) % 2:
                shown.reverse()
            records = [cards.e.source_text(cat, "facts", name) for name in shown] + [
                cards.e.source_text(cat, "web", seen)
            ]
            for text in styles(q):
                system, user = cards.e.prompt(
                    {**q, "q": "\n".join([text, *records]), "need": "both"}, [], cat
                )
                groups[i // 12].append(
                    {"system": system, "user": user, "gold": commands[label]}
                )
    if len({q["user"] for block in groups for q in block}) != 384 or any(
        len(x) != 192 for x in groups
    ):
        raise ValueError("Incomplete style lessons")
    return groups


def config():
    return {
        "version": 1,
        "base": r.config(N),
        "examples": digest(lessons()),
        "methods": list(METHODS),
        "target": [list(row) for row in TARGETS],
        "multiplier": MULTIPLIER,
        "ridge": r.RIDGE,
    }


def patch(method):
    if method not in METHODS:
        raise ValueError("Unknown method")
    return ROOT / (method + ".bin")


def reshape(x, mode):
    """Multiply deviations by two, preserving means. Apply to inputs and residual targets."""
    import torch

    if mode not in METHODS or x.ndim != 2 or len(x) != 192:
        raise ValueError("Missing aligned features")
    if mode == "ridge":
        return x
    indices = torch.arange(len(x), device=x.device).view(12, 4, 4)
    if mode == "shuffled":
        indices = torch.stack(
            [indices[:, :, j].roll(-2 * j, 0) for j in range(4)], dim=-1
        )
    grouped = x[indices]
    means = grouped.mean(2, keepdim=True)
    return means + MULTIPLIER * (grouped - means)


def solve(x, margins):
    import torch

    x = x.double()
    if (
        x.ndim != 2
        or len(x) != 192
        or margins.shape != (192, 2)
        or not torch.isfinite(margins).all()
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Wrong fit design")
    y = x.new_tensor(TARGETS).repeat_interleave(4, 0).repeat(12, 1) - margins.double()
    penalty = r.RIDGE * x.square().sum(1).mean()
    changes = {}
    for mode in METHODS:
        a = reshape(x, mode).reshape_as(x)
        b = reshape(y, mode).reshape_as(y)
        gram = a @ a.T
        gram.diagonal().add_(penalty)
        w = (a.T @ torch.linalg.solve(gram, b)).T
        if not torch.isfinite(w).all():
            raise ValueError("Invalid ridge fit")
        changes[mode] = w.float()
    return changes


def prepare(tok, group, device="cuda"):
    import torch

    (tokens, (rows, cols)), labels, lengths = r.lessons.payload(
        tok, group, device, count=192
    )
    starts = torch.tensor([0, *lengths[:-1]], device=labels.device).cumsum(0)
    gold = labels[starts]
    targets = gold.reshape(12, 4, 4)
    if (
        not torch.all(targets[:, :2] == r.SELECT[0])
        or not torch.all(targets[:, 2] == r.SELECT[1])
        or set(targets[:, 3].flatten().tolist()) != {57445, 14089}
        or rows[starts].tolist() != list(range(192))
    ):
        raise ValueError("Teacher actions changed")
    # Drop every continuation before passing any token through the model.
    ends = cols[starts]
    ids = tokens[:, : int(ends.max()) + 1].clone()
    ids.masked_fill_(
        torch.arange(ids.shape[1], device=ids.device)[None, :] > ends[:, None],
        tok.pad_token_id,
    )
    return (ids, (rows[starts], ends)), gold


def features(body, panel):
    import torch

    ids, (batch, cols) = panel
    return torch.cat(
        [
            r.j.x.forward(
                body, (ids[i : i + 12], (batch[i : i + 12] - i, cols[i : i + 12]))
            )
            for i in range(0, len(ids), 12)
        ]
    )


def measure(head, x, labels):
    import torch

    margins = []
    hit = []
    for vec, goal in zip(x.split(48), labels.split(48), strict=True):
        logits = head(vec).float()
        hit.append(logits.argmax(-1) == goal)
        score = logits[:, r.SELECT]
        logits[:, r.SELECT] = -torch.inf
        margins.append(score - logits.max(-1).values[:, None])
    table = torch.cat(margins)
    if not torch.isfinite(table).all():
        raise ValueError("Nonfinite margins")
    g = table.view(12, 4, 4, 2)
    spread = float((g - g.mean(2, keepdim=True)).square().mean().sqrt())
    wins = torch.cat(hit).view(12, 4, 4)
    return table, [
        *wins.sum((0, 2)).tolist(),
        int(wins.all(1).sum()),
        int(wins.all(1).all(1).sum()),
        spread,
    ]


def experiment(engine, gg):
    import torch

    from ffn_residual import pack

    train, test = [prepare(engine.tok, group) for group in lessons()]
    body = r.j.t.core.backbone_of(engine)
    head = engine.model.lm_head
    if head.weight is not body.embed_tokens.weight or head.bias is not None:
        raise ValueError("Expected tied table")
    key = r.vote.sources(N)[0]
    table = r.table(gg, key)
    original = table.data.reshape(131072, -1)[r.SELECT]
    with r.j.t.rollback(engine):
        r.j.t.core.restore(engine, r.m.decode(gg, key))
        before = head.weight[r.SELECT].clone()
        if not torch.equal(
            before,
            torch.from_numpy(gg.dequantize(original, table.tensor_type)).to(before),
        ):
            raise ValueError("Unexpected original rows")
        x = features(body, train[0])
        margins, initial = measure(head, x, train[1])
        updates = solve(x, margins)
        files, values = {}, {}
        for method, w in updates.items():
            raw = pack((before.float() + w).cpu().contiguous().numpy(), kind=14)
            if raw.shape != original.shape or not (raw != original).any(1).all():
                raise ValueError("Missing tool row")
            path = patch(method)
            path.write_bytes(raw.tobytes())
            if path.read_bytes() != raw.tobytes():
                raise ValueError("Changed packed edit")
            values[method] = torch.from_numpy(gg.dequantize(raw, table.tensor_type)).to(
                before
            )
            files[method] = {"sha256": checksum(path), "norm": float(w.norm())}
        held = features(body, test[0])
        _, base = measure(head, held, test[1])
        for method, value in values.items():
            with r.change(head.weight, value):
                for name, vec, labels in (
                    ("train", x, train[1]),
                    ("fixed", held, test[1]),
                    ("tied", features(body, test[0]), test[1]),
                ):
                    _, files[method][name] = measure(head, vec, labels)
        if (
            not torch.equal(before, head.weight[r.SELECT])
            or measure(head, features(body, test[0]), test[1])[1] != base
        ):
            raise ValueError("Baseline failed to reproduce")
    return {"train": initial, "base": base, "files": files}


def validate(data):
    if set(data["files"]) != set(METHODS):
        raise ValueError("Missing control")
    metrics = [data["base"], data["train"]]
    seen = set()
    for method, entry in data["files"].items():
        file = patch(method)
        if (
            file.stat().st_size != 2 * s.STRIDE
            or checksum(file) != entry["sha256"]
            or entry["sha256"] in seen
            or not 0 < entry["norm"] < math.inf
        ):
            raise ValueError("Invalid correction")
        seen.add(entry["sha256"])
        metrics.extend(entry[k] for k in ("train", "fixed", "tied"))
    for values in metrics:
        if (
            len(values) != 7
            or any(type(x) is not int or not 0 <= x <= 48 for x in values[:6])
            or not 0 <= values[6] < math.inf
            or not 4 * values[5] <= values[4] <= min(values[:4])
        ):
            raise ValueError("Unmatched opening counts")


def checked():
    d = read(DONE)
    if d["config"] != config() or digest(d["data"]) != d["digest"]:
        raise ValueError("Changed inputs")
    validate(d["data"])
    return d["data"]


def fit():
    import torch

    import card_focus

    ROOT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg = config()
    path = r.m.path(r.vote.sources(N)[0])
    if checksum(path) != cfg["base"]["file"]:
        raise ValueError("Wrong base")
    with torch.no_grad(), card_focus.deployed(r.j.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg)
    if checksum(path) != cfg["base"]["file"] or config() != cfg:
        raise ValueError("Inputs changed")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print(checked())


def job():
    from campaign import Work

    return Work(
        "verb-style-fit", DONE, ("./torch-run", "verb_style.py"), (r.marker(N),)
    )


if __name__ == "__main__":
    fit()
