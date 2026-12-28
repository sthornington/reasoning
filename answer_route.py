"""Transfer only the paired component of a wider student's answer computation."""

import math
import random
from contextlib import contextmanager
from statistics import mean

import state_native as n
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, b = n.s, n.b
ROOT = n.ROOT / "answer"
DONE = ROOT / "results.json"
PARENT = "native-steps"
FILES = {
    "route-answer": "1.71B, answer sites",
    "route-invert": "1.71B, reverse signal",
    "route-random": "1.71B, random sites",
    "route-quiet": "1.71B, quiet sites",
}
SEED = 416738
N = s.n.b.f.N
COUNT = 4
RIDGE = 0.05
WEIGHT = 2.0
SETS = {"discovery": 4, "replication": 8}


def path(k):
    if k not in FILES:
        raise ValueError("Unknown answer route")
    return ROOT / (k + ".gguf")


def config():
    return {
        "version": 1,
        "origin": b.config(),
        "parent": n.checked(PARENT)["sha256"],
        "seed": SEED,
        "ridge": RIDGE,
        "weight": WEIGHT,
        "sets": SETS,
        "tokens": "39a2c0fc3260d1945f517ee5bd16ffee4d53cdf1b3a3d3ca3f7e7712ca04fb19",
        "count": COUNT,
        "cases": digest([candidates(i) for i in range(2)]),
    }


def candidates(index):
    # Keep development prompts away from both selection and replication.
    return s.lessons.cases(SEED + index, 4 + 2 * index)


def first(a, b):
    idx = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if idx is None:
        raise ValueError("Identical path")
    return idx, a[idx], b[idx]


def decisions(pair, *, strict):
    """Stop immediately before the first differing work token and answer token."""
    (x, p, a), (y, q, c) = pair
    j, u, v = first(x, y)
    k, l, r = first(p, q)
    m, e, f = first(a, c)
    if strict and (
        (l, r) != (u, v)
        or {e, f} & {u, v, 2, 34, 35}
        or x[j + 1 :] != y[j + 1 :]
        or p[k + 1 :] != q[k + 1 :]
        or not j
        or not k
    ):
        return None
    return {
        "copy": [(x + p[:k], l, r), (y + q[:k], r, l)],
        "answer": [
            (x + p + s.END[:1] + a[:m], e, f),
            (y + q + s.END[:1] + c[:m], f, e),
        ],
    }


def select(rows, size):
    if len(rows) != 256:
        raise ValueError("Expected 32 candidate pairs in each of four domains")
    panel = {"answer": [], "copy": []}
    ids = []
    for d in range(4):
        start = 64 * d
        successes = 0
        for j in range(start, start + 64, 2):
            record = decisions(rows[j : j + 2], strict=True)
            if record is None:
                continue
            for key, values in panel.items():
                values.extend(record[key])
            ids.append(j // 2)
            successes += 1
            if successes == size:
                break
        if successes != size:
            raise ValueError("Insufficient matched questions")
    return panel, ids


def material(tok):
    import state_trace as trace

    lessons = s.lessons.lessons()
    items = s.lessons.encode_all(tok, lessons)
    if digest(items) != s.checked("steps")["batches"]:
        raise ValueError("Changed lesson tokens")
    used = {q for rows, _ in lessons for q, _, _ in rows}
    used.update(
        q for k in trace.SPLITS for pair in trace.problems(k) for q, _, _ in pair
    )
    used.update(q.prompt for q in s.live.fresh())
    panels, selected = {}, {}
    for index, (name, size) in enumerate(SETS.items()):
        examples = [row for pair in candidates(index) for row in pair]
        for q, _, _ in examples:
            if q in used:
                raise ValueError("Repeated question")
            used.add(q)
        panels[name], selected[name] = select(s.lessons.encode(tok, examples), size)
    train, anchors = [], []
    for rows, extras in items:
        for j in range(0, len(rows), 2):
            record = decisions(rows[j : j + 2], strict=False)
            train.extend(x for x, _, _ in record["answer"])
            anchors.extend(x for x, _, _ in record["copy"])
        anchors.extend(x for x, _ in extras)
    if (len(train), len(anchors)) != (512, 832):
        raise ValueError("Missing anchor")
    return panels, selected, train, anchors


def half_diff(values):
    if not len(values) or len(values) % 2:
        raise ValueError("Unpaired activations")
    return (values[::2].float() - values[1::2].float()) / 2


def expand(values):
    import torch

    return torch.stack([values, -values], dim=1).flatten(0, 1)


def collect(engine, prompts):
    """Read the entire post-adapter down projection, including the base weights."""
    import torch

    layers = s.n.base.core.layers_of(engine)
    output = [[] for _ in layers]
    handles = []

    def grab(i):
        def hook(module, args, out):
            output[i].append(out[rows, ends].clone())

        return hook

    try:
        for i, layer in enumerate(layers):
            handles.append(layer.mlp.down_proj.register_forward_hook(grab(i)))
        for start in range(0, len(prompts), 16):
            ids, (rows, ends, _) = s.n.transfer.batch(
                [(x, [2]) for x in prompts[start : start + 16]],
                engine.tok.pad_token_id,
                "cuda",
            )
            s.n.base.core.backbone_of(engine)(input_ids=ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return [half_diff(torch.cat(v)) for v in output]


@contextmanager
def add_contrast(engine, donor, indices, direction):
    """Inject a zero-mean perturbation once per example at its last position."""
    import torch

    handles = []
    if not indices or len(set(indices)) != len(indices) or direction not in (-1, 1):
        raise ValueError("Invalid perturbation")
    layers = s.n.base.core.layers_of(engine)
    cursors = dict.fromkeys(indices, 0)

    def attach(i):
        def hook(module, args, out):
            cursor = cursors[i]
            stop = cursor + len(out)
            if len(out) % 2 or stop > len(ends):
                raise ValueError("Incomplete swap")
            delta = expand(values[i][cursor // 2 : stop // 2])
            key = (torch.arange(len(out), device=out.device), ends[cursor:stop])
            result = out.clone()
            result[key] = out[key] + direction * delta.to(out)
            cursors[i] = stop
            return result

        return hook

    values, ends = donor
    try:
        for i in indices:
            handles.append(layers[i].mlp.down_proj.register_forward_hook(attach(i)))
        yield
        if set(cursors.values()) != {len(ends)}:
            raise ValueError("Missing intervention")
    finally:
        for handle in handles:
            handle.remove()


def measure(engine, rows):
    v = s.predict(engine, [rows])[0]
    return {
        "margin": v[:, 0].view(-1, 2).mean(1).tolist(),
        "both": v[:, 1].bool().view(-1, 2).all(1).tolist(),
    }


def differences(a, b):
    return [x - y for x, y in zip(a["margin"], b["margin"], strict=True)]


def choose(single):
    scores = [mean(differences(v["aligned"], v["reversed"])) / 2 for v in single]
    if len(scores) != N or not all(map(math.isfinite, scores)):
        raise ValueError("Incomplete scan")
    best = sorted(sorted(range(N), key=scores.__getitem__, reverse=True)[:COUNT])
    others = [i for i in range(N) if i not in best]
    quiet = sorted(sorted(others, key=lambda i: abs(scores[i]))[:COUNT])
    control = sorted(
        random.Random(SEED).sample([i for i in others if i not in quiet], COUNT)
    )
    return {"answer": best, "quiet": quiet, "random": control}


def treatments(engine, data, targets, panels):
    import torch

    for label, probes in panels.items():
        record = {}
        for kind, rows in probes.items():
            src = (
                targets[label][kind],
                torch.tensor([len(x) - 1 for x, _, _ in rows], device="cuda"),
            )
            base = measure(engine, rows)

            def sweep(indices, rows=rows, src=src):
                both = {}
                for k, direction in (("aligned", 1), ("reversed", -1)):
                    with add_contrast(engine, src, indices, direction):
                        both[k] = measure(engine, rows)
                return both

            if label == "discovery" and kind == "answer":
                data["single"] = [sweep([i]) for i in range(N)]
                data["sites"] = choose(data["single"])
                print("Selected", data["sites"], flush=True)
            record[kind] = {
                "parent": base,
                **{k: sweep(idx) for k, idx in data["sites"].items()},
            }
            if measure(engine, rows) != base:
                raise ValueError("Probe rollback")
        data[label] = record
        print("Verified swaps", label, flush=True)


def fit_one(old, x, anchors, target, sign):
    """Ridge around the current adapter followed by exact reduced-rank regression."""
    import torch

    if sign not in (-1, 1) or len(x) != 2 * len(target):
        raise ValueError("Unmatched target")
    pairs = half_diff(x)
    avg = (x[::2].float() + x[1::2].float()) / 2
    return fit_change(
        old, pairs, torch.cat((avg, anchors.float())), sign * target.float()
    )


def fit_change(old, delta_rows, anchors, changes):
    """Reduced-rank update with a ridge penalty relative to the existing adapter."""
    import torch

    a, bm = (p.float() for p in old)
    rank = len(a)
    gain = s.d.ALPHA / s.d.RANK
    design = torch.cat((WEIGHT * delta_rows.float(), anchors.float()))
    gram = design.T @ design
    ridge = RIDGE * gram.diagonal().mean()
    if not torch.isfinite(ridge) or ridge <= 0:
        raise ValueError("Empty design")
    gram.diagonal().add_(ridge)
    L = torch.linalg.cholesky(gram)
    rhs = WEIGHT**2 * (delta_rows.float().T @ changes.float())
    C = torch.linalg.solve_triangular(L, rhs, upper=False) + (L.T @ a.T) @ bm.T * gain
    # ||L.T @ W - C||_F^2 has the same minimizer as the original objective.
    _, vec = torch.linalg.eigh(C @ C.T)
    basis = vec[:, -rank:]
    left = torch.linalg.solve_triangular(L.T, basis, upper=True)
    right = C.T @ basis / gain
    scale = (
        (right.norm(dim=0) / left.norm(dim=0).clamp_min(1e-12)).clamp_min(1e-12).sqrt()
    )
    result = (
        (left * scale).T.contiguous().to(old[0]),
        (right / scale).contiguous().to(old[1]),
    )
    if not all(torch.isfinite(p).all() for p in result):
        raise ValueError("Nonfinite solution")
    return result


def predictions(engine, panels):
    return {
        k: {p: measure(engine, rows) for p, rows in v.items()}
        for k, v in panels.items()
    }


def donor_info(engine, g, inputs):
    panels, _, train, _ = inputs
    params = b.donor(g)
    with s.d.install(engine, params):
        reference = predictions(engine, panels)
        probes = {
            label: {k: collect(engine, [x for x, _, _ in v]) for k, v in panel.items()}
            for label, panel in panels.items()
        }
        targets = collect(engine, train)
    return reference, probes, targets


def refits(engine, g, parent, data, x, targets, panels):
    for key in FILES:
        kind = key.removeprefix("route-")
        ids = data["sites"]["answer" if kind == "invert" else kind]
        fitted = list(parent)
        for i in ids:
            fitted[i] = fit_one(
                parent[i], *x[i], targets[i], -1 if kind == "invert" else 1
            )
        with s.d.install(engine, fitted):
            active = predictions(engine, panels)
        saved = s.d.export(g, path(key), fitted)
        with s.d.install(engine, saved):
            if predictions(engine, panels) != active:
                raise ValueError("Export changed answers")
        data["edits"][key] = {
            "sha256": checksum(path(key)),
            "bytes": path(key).stat().st_size,
            "panels": active,
            "layers": ids,
        }
        print(key, "verified", flush=True)


def validate(data):
    if set(data["edits"]) != set(FILES) or data["sites"] != choose(data["single"]):
        raise ValueError("Changed selection or missing refit")

    def verify(label, val):
        count = 4 * SETS[label]
        if (
            len(val["margin"]) != count
            or not all(map(math.isfinite, val["margin"]))
            or len(val["both"]) != count
            or not all(type(v) is bool for v in val["both"])
        ):
            raise ValueError("Incomplete pair measurements")

    def control(label, pair):
        if set(pair) != {"aligned", "reversed"}:
            raise ValueError("Missing reverse intervention")
        for val in pair.values():
            verify(label, val)

    for v in data["single"]:
        control("discovery", v)
    for label in SETS:
        for kind in ("copy", "answer"):
            record = data[label][kind]
            verify(label, record["parent"])
            verify(label, data["donor"][label][kind])
            for key in data["sites"]:
                control(label, record[key])
            for key, edit in data["edits"].items():
                verify(label, edit["panels"][label][kind])
    for k, edit in data["edits"].items():
        kind = k.removeprefix("route-")
        if (
            edit["layers"] != data["sites"]["answer" if kind == "invert" else kind]
            or edit["sha256"] != checksum(path(k))
            or edit["bytes"] != path(k).stat().st_size
            or edit["bytes"] != n.path(PARENT).stat().st_size
        ):
            raise ValueError("Changed adapter")


def checked():
    record = read(DONE)
    if record["config"] != config() or record["digest"] != digest(record["data"]):
        raise ValueError("Changed activation experiment")
    validate(record["data"])
    return record["data"]


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    with torch.no_grad(), s.card_focus.deployed(s.n.SOURCE) as (engine, g):
        inputs = material(engine.tok)
        if digest(inputs) != cfg["tokens"]:
            raise ValueError("Different tokenization")
        reference, probes, targets = donor_info(engine, g, inputs)
    del engine
    torch.cuda.empty_cache()
    data = {"donor": reference, "edits": {}}
    panels, _, train, anchors = inputs
    with torch.no_grad(), b.narrow(cfg["origin"]) as (engine, g):
        if material(engine.tok) != inputs:
            raise ValueError("Different recipient inputs")
        parent = b.load_adapter(g, n.path(PARENT), cfg["parent"], b.fold.WIDTH)
        before = predictions(engine, panels)
        with s.d.install(engine, parent):
            treatments(engine, data, probes, panels)
            x = b.capture(engine, (train, anchors))
        refits(engine, g, parent, data, x, targets, panels)
        with s.d.install(engine, parent):
            if predictions(engine, panels) != {
                k: {p: v["parent"] for p, v in data[k].items()} for k in SETS
            }:
                raise ValueError("Parent rollback")
        if before != predictions(engine, panels):
            raise ValueError("Adapter rollback")
    validate(data)
    if cfg != config():
        raise ValueError("Inputs changed")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})


def job():
    from campaign import Work

    return Work(
        "paired-answer-route",
        DONE,
        ("./torch-run", "answer_route.py"),
        (b.DONE, n.marker(PARENT)),
    )


if __name__ == "__main__":
    run()
