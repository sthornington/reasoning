"""Fit a missing request state with a correction to one packed database row."""

import math

import verb_switch as s
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r = s.r
ROOT = s.ROOT / "four"
DONE = ROOT / "fit.json"
METHODS = ("protected", "opposite", "plain")
N = 24


def examples():
    import card_order_fit as cards

    cat = read(cards.e.SNAPSHOT)
    old = r.lessons.examples()
    if digest(old) != r.lessons.LESSONS:
        raise ValueError("Earlier lessons changed")
    new = [cards.rows(q, cat)[5] for q in cards.lessons()]
    groups = [group + new[j * 12 : j * 12 + 12] for j, group in enumerate(old)]
    if len({q["user"] for group in groups for q in group}) != 144 or any(
        [v["gold"] for v in group[60:]] != [v["gold"] for v in group[12:24]]
        for group in groups
    ):
        raise ValueError("Fourth state must require the same card as the second")
    return groups


def config():
    cfg = r.config(N)
    return {
        "version": 1,
        "model": cfg,
        "matched": r.checked(N)["files"][r.key(N, "matched")]["sha256"],
        "examples": digest(examples()),
        "methods": list(METHODS),
        "ridge": r.RIDGE,
        "margin": r.MARGIN,
    }


def solve(anchor, requested, required):
    """Project in float64 using only the numerical row space of the protected states."""
    import torch

    a, x, y = [z.detach().cpu().double() for z in (anchor, requested, required)]
    if (
        a.ndim != 2
        or x.ndim != 2
        or x.shape[1] != a.shape[1]
        or y.shape != (len(x),)
        or not all(torch.isfinite(z).all() for z in (a, x, y))
        or y.min() < 0
        or y.max() <= 0
    ):
        raise ValueError("Bad correction inputs")
    _, singular, v = torch.linalg.svd(a, full_matrices=False)
    rank = int(
        (singular > singular.max() * max(a.shape) * torch.finfo(a.dtype).eps).sum()
    )
    v = v[:rank]
    z = x - (x @ v.T) @ v

    def fit(features):
        gram = features @ features.T
        ridge = r.RIDGE * gram.diagonal().mean()
        if not ridge > 1e-15:
            raise ValueError("No independent direction")
        gram.diagonal().add_(ridge)
        return features.T @ torch.linalg.solve(gram, y)

    w = fit(z)
    if (a @ w).abs().max() > 1e-7:
        raise ValueError("Protected score moved")
    return rank, {"protected": w, "opposite": -w, "plain": fit(x)}


def correction(x, starts, head):
    import torch

    extra = starts[60:]
    token = r.SELECT[0]
    logits = head(x[extra]).float()
    own = logits[:, token].clone()
    logits[:, token] = -torch.inf
    target = (logits.max(-1).values + r.MARGIN - own).clamp_min(0)
    mask = torch.ones(len(x), dtype=torch.bool, device=x.device)
    mask[extra] = False
    a = x[mask]
    rank, changes = solve(a, x[extra], target)
    return a, rank, changes


def patch(method):
    if method not in METHODS:
        raise ValueError("Unknown correction")
    return ROOT / (method + ".bin")


def metrics(x, starts, labels, head):
    wins = head(x[starts]).argmax(1) == labels
    wanted = [*wins[:36].reshape(3, 12), wins[60:]]
    return [int(i.sum()) for i in wanted] + [
        int((wanted[0] & wanted[1] & wanted[2] & wanted[3]).sum())
    ]


def experiment(engine, gg):
    import torch

    from ffn_residual import pack

    train, test = [
        r.lessons.payload(engine.tok, group, "cuda", count=72) for group in examples()
    ]
    body = r.j.t.core.backbone_of(engine)
    head = engine.model.lm_head
    if head.weight is not body.embed_tokens.weight or head.bias is not None:
        raise ValueError("Need tied weights")
    key = r.key(N, "matched")
    table = r.table(gg, key)
    raw = table.data.reshape(131072, -1)[r.SELECT]
    matched = torch.from_numpy(gg.dequantize(raw, table.tensor_type)).to(head.weight)

    def states(batch):
        x, starts, labels = r.activations(body, head, batch, count=72)
        if labels[60:].tolist() != [r.SELECT[0]] * 12:
            raise ValueError("Fourth state did not require a database request")
        return x, starts, labels

    with r.j.t.rollback(engine):
        r.j.t.core.restore(engine, r.m.decode(gg, key))
        with r.change(head.weight, matched):
            x, starts, _ = states(train)
            anchors, rank, changes = correction(x, starts, head)
            files = {}
            frozen = {}
            for method, w in changes.items():
                row = matched[:1].float() + w.to(x.device, torch.float32)
                packed = pack(row.cpu().contiguous().numpy(), kind=14)
                if (
                    packed.shape != (1, s.STRIDE)
                    or packed.tobytes() == raw[0].tobytes()
                ):
                    raise ValueError("Unchanged or incomplete database row")
                path = patch(method)
                path.write_bytes(packed.tobytes())
                if path.read_bytes() != packed.tobytes():
                    raise ValueError("Correction did not reload")
                value = matched.clone()
                value[0] = torch.from_numpy(
                    gg.dequantize(packed, table.tensor_type)[0]
                ).to(value)
                delta = value[0].double() - matched[0].double()
                stats = [
                    float(w.norm()),
                    float(delta.norm()),
                    float((anchors.double() @ w.to(x.device)).abs().max()),
                    float((anchors.double() @ delta).abs().max()),
                ]
                files[method] = {"sha256": checksum(path), "stats": stats}
                frozen[method] = value

            # Only now extract the independent check activations.
            held = states(test)
            ref = metrics(*held, head)
            for method, value in frozen.items():
                with r.change(head.weight, value):
                    files[method]["fixed"] = metrics(*held, head)
                    files[method]["tied"] = metrics(*states(test), head)
            if (
                not torch.equal(head.weight[r.SELECT], matched)
                or metrics(*states(test), head) != ref
            ):
                raise ValueError("Matched model did not reproduce")
    return {"anchors": len(anchors), "rank": rank, "files": files, "matched": ref}


def validate(data):
    if (
        set(data["files"]) != set(METHODS)
        or not 1 <= data["rank"] <= data["anchors"] < 3072
    ):
        raise ValueError("Missing intervention")
    metrics = [data["matched"]]
    seen = set()
    for k, v in data["files"].items():
        path = patch(k)
        if (
            path.stat().st_size != s.STRIDE
            or checksum(path) != v["sha256"]
            or v["sha256"] in seen
            or len(v["stats"]) != 4
            or any(not math.isfinite(x) or x < 0 for x in v["stats"])
            or (k != "plain" and v["stats"][2] > 1e-7)
        ):
            raise ValueError("Changed database row")
        seen.add(v["sha256"])
        metrics.extend([v["fixed"], v["tied"]])
    for values in metrics:
        if (
            len(values) != 5
            or any(type(x) is not int or not 0 <= x <= 12 for x in values)
            or min(values[:4]) < values[-1]
        ):
            raise ValueError("Invalid token decision counts")


def checked():
    obj = read(DONE)
    if config() != obj["config"] or digest(obj["data"]) != obj["digest"]:
        raise ValueError("Stale four-state edit")
    validate(obj["data"])
    return obj["data"]


def fit():
    import torch

    import card_focus

    ROOT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg = config()
    path = r.m.path(r.key(N, "matched"))
    if checksum(path) != cfg["matched"]:
        raise ValueError("Wrong matched source")
    with torch.no_grad(), card_focus.deployed(r.j.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg)
    if config() != cfg or checksum(path) != cfg["matched"]:
        raise ValueError("Changed training inputs")
    validate(data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print(checked())


def job():
    from campaign import Work

    return Work("verb-four-fit", DONE, ("./torch-run", "verb_four.py"), (r.marker(N),))


if __name__ == "__main__":
    fit()
