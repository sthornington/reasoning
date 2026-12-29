"""Fit a single physical up projection to responses under opposite evidence."""

import math

import rule_strength as m
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, r, t, p = m.s, m.r, m.t, m.p
f, g, inv = m.edit.f, m.edit.g, m.edit.inv
PARENT = m.BASE
DONE = r.ROOT / "center.json"
PREFIX = "96fe5c85f78e62bd5f588fc8d312d86f36eb96b85fa5ac93dda4c02c80b93f86"
CENTER, COMMON, SELF, OPEN = (
    "track-24-" + k for k in ("cuecontrast", "cuecommon", "cueself", "cueopen")
)
FILES = (CENTER, COMMON, SELF, OPEN)


def job():
    from campaign import Work

    return Work("rule-center", DONE, ("./torch-run", "rule_center.py"), (m.DONE,))


def config():
    cfg, channels = m.config()
    rows = m.edit.config()[1]
    links = inv.paired(rows)[1]
    if tuple(r.CENTER) != FILES or cfg["ridge"] != r.cp.d.r.RIDGE:
        raise ValueError("Changed physical conditions")
    return (
        {
            **cfg,
            "center": 1,
            "training": digest(rows),
            "links": digest(links),
            "centering": list(FILES),
            "prefix": PREFIX,
        },
        channels,
        rows,
        links,
    )


def prefixes(tok, rows):
    tokens = r.live.pr.tokenize(tok, [(r.live.DIRECT, text) for text, _, _ in rows])[
        "direct"
    ]
    names = [tok.encode(" " + n, add_special_tokens=False)[0] for n in r.NAMES]
    full = [seq + [names[v[1]]] for seq, v in zip(tokens, rows, strict=True)]
    if digest(full) != PREFIX:
        raise ValueError("Changed continuation prompt")
    return full


def capture(body, batch, pad):
    import torch

    outputs = []
    for start in range(0, len(batch), 72):
        seqs = batch[start : start + 72]
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(v, device="cuda") for v in seqs],
            batch_first=True,
            padding_value=pad,
        )
        pos = (
            torch.arange(len(ids), device=ids.device),
            ids.new_tensor([len(z) - 1 for z in seqs]),
        )
        feature, _, raw, _ = g.capture(body, (ids, pos))
        outputs.append((feature, g.rms(body, raw)))
    return tuple(torch.cat(part) for part in zip(*outputs, strict=True))


def targets(response, scales, links):
    """Preserve names and instruction indices, reverse only evidence polarity."""
    import torch

    link = dict(links)
    if (
        response.ndim != 2
        or scales.shape != (len(response),)
        or not links
        or len(link) != len(links)
        or not torch.isfinite(scales).all()
        or (scales <= 0).any()
        or any(
            i not in range(len(response))
            or j == i
            or link.get(j) != i
            or i % 2 != j % 2
            or link.get(i ^ 1) != (j ^ 1)
            for i, j in links
        )
    ):
        raise ValueError("Incomplete matched changes")
    a, b = torch.tensor(links, device=response.device).T
    z = response / scales[:, None]
    fixed = (z[a] + z[a ^ 1]) * 0.5
    flipped = (z[b] + z[b ^ 1]) * 0.5
    scale = scales[a, None]
    diff = (fixed - flipped) * scale
    return a, {
        CENTER: diff,
        COMMON: (fixed + flipped) * scale,
        SELF: 2 * response[a],
        OPEN: diff,
    }


def solve(x, after, anchors, rows, scales, links):
    import torch

    if (
        after.shape != x.shape
        or rows.shape[1] != x.shape[1]
        or anchors.shape[1] != x.shape[1]
    ):
        raise ValueError("Incompatible protected inputs")
    ids, wants = targets(x @ rows.T, scales, links)

    def fit(keys, protect):
        stack = [x[ids] / math.sqrt(f.COPIES), anchors]
        if protect:
            stack.append(after[ids] / math.sqrt(f.COPIES))
        covariates = torch.cat(stack)
        preserved = torch.cat(stack[1:]) @ rows.T
        y = torch.cat(
            [torch.cat([wants[k] / math.sqrt(f.COPIES), preserved]) for k in keys],
            dim=1,
        )
        result = r.cp.d.r.fit(covariates, rows.repeat(len(keys), 1), y)
        return dict(zip(keys, result.chunk(len(keys)), strict=True))

    return {**fit((CENTER, COMMON, SELF), True), **fit((OPEN,), False)}, ids, wants


def experiment(engine, body, gg, cfg, channels, rows, links):
    import torch

    import bit_tensors
    from ffn_residual import pack

    def load(k):
        source = gg.GGUFReader(str(t.path(k)))
        return tuple(bit_tensors.decode(v, "cuda") for v in p.values(source))

    layer = body.layers[p.LAYER]
    base = load(PARENT)
    seqs = prefixes(engine.tok, rows)
    tok = engine.tok
    inputs = [v[:-1] for v in seqs]
    with t.rollback(engine):
        t.core.assign(layer, base)
        x, scales = capture(body, inputs, tok.pad_token_id)
        after = capture(body, seqs, tok.pad_token_id)[0]
        anchors = f.protected(engine, body)
    old = base[1][channels].float()
    fit, ids, wants = solve(x, after, anchors, old, scales, links)
    files = {}
    for k, w in fit.items():
        packed = pack(w.cpu().contiguous().numpy(), kind=12)
        files[k] = m.export(gg, cfg, channels, k, packed=packed)
        print("Packed", k, flush=True)
    probes = g.payload(
        tok, [q for q in r.panels()["train"] if q.domain == "riddle"], "train"
    )
    before = s.x.forward(body, probes)
    for k, doc in files.items():
        weights = load(k)
        expect = base[1].clone()
        expect[channels] = weights[1][channels]
        if not all(
            torch.equal(a, b)
            for a, b in zip(weights, (base[0], expect, base[2]), strict=True)
        ):
            raise ValueError("Changed other channels")
        saved = weights[1][channels].float()

        def rms(z):
            return float(z.square().mean().sqrt())

        change = saved - old
        doc["metrics"] = [
            rms(change),
            rms(x[ids] @ old.T - wants[k]),
            rms(x[ids] @ fit[k].T - wants[k]),
            rms(x[ids] @ saved.T - wants[k]),
            rms(after[ids] @ change.T),
            rms(anchors @ change.T),
        ]
        with t.rollback(engine):
            t.core.assign(layer, weights)
            result = s.x.forward(body, probes)
            t.core.assign(layer, load(k))
            if not torch.equal(result, s.x.forward(body, probes)):
                raise ValueError("Reload failed")
        if not torch.equal(s.x.forward(body, probes), before):
            raise ValueError("Rollback failed")
        print("Validated", k, flush=True)
    return files


def validate(cfg, files):
    if (
        set(files) != set(FILES)
        or len({cfg["signed_source"]} | {v["sha256"] for v in files.values()})
        != len(FILES) + 1
        or any(
            len(v["sha256"]) != 64
            or len(v["metrics"]) != 6
            or not all(0 <= z < math.inf for z in v["metrics"])
            or v["metrics"][0] == 0
            or t.path(k).stat().st_size != cfg["bytes"]
            for k, v in files.items()
        )
    ):
        raise ValueError("Incomplete physical exports")


def verified():
    cfg = config()[0]
    doc = read(DONE)
    if cfg != doc["config"] or digest(doc["files"]) != doc["digest"]:
        raise ValueError("Changed centering study")
    validate(cfg, doc["files"])
    return cfg, doc["files"]


def checked(k):
    cfg, files = verified()
    return {**cfg, "sha256": files[k]["sha256"]}


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg, channels, rows, links = config()

    def check():
        s.check_files(cfg)
        if checksum(t.path(PARENT)) != cfg["signed_source"]:
            raise ValueError("Changed signed file")

    check()
    with (
        torch.no_grad(),
        card_focus.deployed(t.b.SOURCE) as (engine, gg),
        s.recipient(engine, gg) as body,
    ):
        files = experiment(engine, body, gg, cfg, channels, rows, links)
    check()
    if cfg != config()[0] or any(
        checksum(t.path(k)) != v["sha256"] for k, v in files.items()
    ):
        raise ValueError("Changed fitted file")
    validate(cfg, files)
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    verified()


if __name__ == "__main__":
    run()
