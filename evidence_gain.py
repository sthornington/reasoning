"""Recover evidence-dependent decisions using only final normalization gains."""

import itertools
import math
import random
import shutil

import evidence_weight as w
import trained_order
from inquiry import write
from skills_probe import digest
from width_study import read

e, m, t = w.e, w.m, w.t
PARENT = w.PLAIN
TARGET, COMMON, SHUFFLED = m.GAIN
DONE = m.ROOT / "evidence-gains.json"
NAME = "output_norm.weight"
SEED = 2407251
RIDGE, LIMIT, MARGIN = 0.01, 0.10, 2.0
N = 4 * e.QUADS


@trained_order.source_snapshot()
def config():
    data = w.checked()
    return {
        "version": 1,
        "source": data["files"][PARENT],
        "study": digest(data),
        "prompts": e.PROMPTS,
        "tokens": e.TOKENS,
        "seed": SEED,
        "ridge": RIDGE,
        "limit": LIMIT,
        "margin": MARGIN,
    }


def calls(gaps, shift=0.0):
    """Compare web only with verdicts. Ties do not count as correct."""
    if len(gaps) != N or not all(math.isfinite(v) for v in gaps):
        raise ValueError("Invalid web margins")
    ok = [(g + shift) * (1 if i % 4 in (1, 2) else -1) > 0 for i, g in enumerate(gaps)]
    return [
        sum(ok[i] for i in range(N) if i % 4 in (0, 3)),
        sum(ok[i] for i in range(N) if i % 4 in (1, 2)),
        sum(all(ok[i : i + 4]) for i in range(0, N, 4)),
    ]


def offset(gaps):
    points = sorted({-v for v in gaps})
    shifts = [0.0, points[0] - 1, points[-1] + 1]
    shifts.extend((a + b) / 2 for a, b in itertools.pairwise(points))

    def key(s):
        a, b, c = calls(gaps, s)
        return c, a + b, -abs(s)

    return max(shifts, key=key)


def features(hidden, head):
    import torch

    if hidden.ndim != 2 or len(hidden) != e.COUNT or head.shape != (3, hidden.shape[1]):
        raise ValueError("Expected the first position of each full prompt")
    logits = hidden @ head.T
    winners = logits[:, 1:].argmax(1) + 1
    signed = hidden * (head[0] - head[winners])
    protect = hidden * (head[1] - head[2])
    return torch.cat([signed, protect]), signed.sum(1)


def fit(hidden, head):
    """Solve in the row space. The entire function sees only the fit split."""
    import torch

    design, gaps = features(hidden, head)
    shift = offset(gaps[:N].tolist())
    change = gaps.new_tensor([-MARGIN, MARGIN, MARGIN, -MARGIN] * e.QUADS) - gaps[:N]
    perm = random.Random(SEED).sample(range(N), N)
    rhs = design.new_zeros((len(design), 3))
    rhs[:N] = torch.stack([change, change.new_full((N,), shift), change[perm]], 1)
    rhs[60:72] = (-MARGIN - gaps[60:72]).clamp(max=0)[:, None]
    scaled = solve(design, rhs)
    return dict(zip((TARGET, COMMON, SHUFFLED), scaled.T, strict=True)), shift


def solve(design, rhs):
    import torch

    gram = design @ design.T
    ridge = RIDGE * gram.diagonal().mean()
    if not ridge > 0:
        raise ValueError("Degenerate normalization inputs")
    gram.diagonal().add_(ridge)
    raw = design.T @ torch.linalg.solve(gram, rhs)
    scaled = raw / (raw.square().mean(0).sqrt() / LIMIT).clamp(min=1)
    if not torch.isfinite(scaled).all():
        raise ValueError("Nonfinite gain change")
    return scaled


def norm_tensor(reader):
    (v,) = [v for v in reader.tensors if v.name == NAME]
    if v.tensor_type.name != "F32" or v.data.size != m.f.HIDDEN:
        raise ValueError("Unexpected last normalization")
    return v


def export(gg, parent, k, values, *, source=PARENT):
    import numpy as np
    import torch

    if k not in (m.GAIN if source == PARENT else m.ROUTES if source == COMMON else {}):
        raise ValueError("Unexpected destination")
    path = m.path(k)
    tmp = path.with_suffix(".partial")
    shutil.copyfile(m.path(source), tmp)
    v = norm_tensor(parent)
    a = v.data_offset
    b = a + v.data.nbytes
    data = values.detach().cpu().float().numpy()
    if data.shape != (m.f.HIDDEN,) or not np.isfinite(data).all():
        raise ValueError("Invalid scale vector")
    with tmp.open("r+b") as out:
        out.seek(a)
        if out.write(data.tobytes()) != b - a:
            raise ValueError("Incomplete write")
    other = gg.GGUFReader(str(tmp))
    plain = norm_tensor(other)
    if (
        plain.data_offset != a
        or not np.array_equal(plain.data.ravel(), data)
        or not np.array_equal(parent.data[:a], other.data[:a])
        or not np.array_equal(parent.data[b:], other.data[b:])
    ):
        raise ValueError("Unexpected difference outside final norm or failed readback")
    result = torch.from_numpy(plain.data.ravel().copy()).to(values)
    tmp.replace(path)
    return result


def execute(engine, gg, cfg):
    import torch

    body = t.core.backbone_of(engine)
    norm = body.norm.weight
    head = engine.model.lm_head
    reader = gg.GGUFReader(str(m.path(PARENT)))
    base = norm.detach().clone()
    if head.bias is not None or not torch.equal(
        base, torch.from_numpy(norm_tensor(reader).data.ravel().copy()).to(base)
    ):
        raise ValueError("Unexpected readout")
    weights = head.weight[[e.WEB, e.YES, e.NO]].detach().cpu().double()
    groups = e.encoded(engine.tok)
    batches = [
        [e.batch(rows[j:], engine.tok.pad_token_id, "cuda") for j in (0, N)]
        for rows in groups
    ]

    def capture(pair):
        return torch.cat([e.x.forward(body, p) for p in pair])

    def margins(hidden):
        return features(hidden.cpu().double(), weights)[1].tolist()

    original = e.x.forward(body, batches[0][0])
    files, edits, results = {}, {}, {}
    with t.rollback(engine):
        t.core.restore(engine, m.decode(gg, PARENT))
        first = capture(batches[0])
        delta, shift = fit(first.cpu().double(), weights)
        before = [first, capture(batches[1])]
        results[PARENT] = [margins(x) for x in before]
        with trained_order.source_snapshot():
            prior = w.checked()["contrast"][PARENT]
        if [e.measure(engine, z[:N]) for z in before] != prior:
            raise ValueError("Source first-token contrast changed")
        for k, change in delta.items():
            values = (base.cpu().double() * (1 + change)).bfloat16().to(base)
            actual = export(gg, reader, k, values)
            edits[k] = [
                int((actual != base).sum()),
                float((actual.double() / base.double() - 1).square().mean().sqrt()),
            ]
            try:
                norm.copy_(values)
                expected = [capture(pair) for pair in batches]
                norm.copy_(actual)
                if any(
                    not torch.equal(h, capture(pair))
                    for h, pair in zip(expected, batches, strict=True)
                ):
                    raise ValueError("Gain reload mismatch")
                results[k] = [margins(x) for x in expected]
            finally:
                norm.copy_(base)
            if not torch.equal(first, capture(batches[0])):
                raise ValueError("Gain rollback failed")
            files[k] = {**cfg["source"], "sha256": m.checksum(m.path(k))}
            print(k, edits[k], [calls(x[:N]) for x in results[k]], flush=True)
    if not torch.equal(original, e.x.forward(body, batches[0][0])):
        raise ValueError("Model rollback failed")
    return {"files": files, "edits": edits, "offset": shift, "margins": results}


def validate(cfg, data):
    files = data["files"]
    base = cfg["source"]
    if (
        set(files) != set(m.GAIN)
        or set(data["edits"]) != set(files)
        or set(data["margins"]) != {PARENT, *files}
        or len({v["sha256"] for v in [base, *files.values()]}) != len(files) + 1
    ):
        raise ValueError("Missing or duplicate file")
    for k, v in files.items():
        count, size = data["edits"][k]
        if (
            v != {**base, "sha256": v["sha256"]}
            or not 0 < count <= m.f.HIDDEN
            or not 0 < size <= LIMIT + 0.005
        ):
            raise ValueError("Invalid deployment")
    for pair in data["margins"].values():
        if len(pair) != 2 or any(
            len(x) != e.COUNT or not all(math.isfinite(a) for a in x) for x in pair
        ):
            raise ValueError("Invalid first-token measurements")
    if data["offset"] != offset(data["margins"][PARENT][0][:N]):
        raise ValueError("Changed fit offset")


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed gain study")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work("evidence-gain", DONE, ("./torch-run", "evidence_gain.py"), (w.DONE,))


def run():
    import torch

    import card_focus

    cfg = config()
    torch.set_num_threads(2)
    if m.checksum(m.path(PARENT)) != cfg["source"]["sha256"]:
        raise ValueError("Wrong source model")
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        data = execute(engine, gg, cfg)
    if config() != cfg or any(
        m.checksum(m.path(k)) != v["sha256"]
        for k, v in {PARENT: cfg["source"], **data["files"]}.items()
    ):
        raise ValueError("File changed during calibration")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
