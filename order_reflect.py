"""Fit the low-rank linear correction implied by a simultaneous activation swap."""

import argparse
import math
import re
from contextlib import contextmanager
from statistics import mean

import order_repeat as rep
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

f, gate = rep.f, rep.gate
s, d = f.s, f.s.d
ROOT = f.ROOT / "reflection"
EXTRA = 12
SCALE = d.ALPHA / d.RANK
RANK = d.RANK + EXTRA
ALPHA = SCALE * RANK
STEPS = {"pad": 0.0, "full": 1.0, "half": 0.5, "reverse": -1.0}
NAMES = (
    "Ashlar",
    "Bollard",
    "Cistern",
    "Dovetail",
    "Entablature",
    "Finial",
    "Gable",
    "Hearth",
    "Jamb",
    "Keystone",
    "Lintel",
    "Mullion",
)
PANELS = ("First", "Independent", "New names")


def marker(kind):
    f.marker(kind)
    return ROOT / kind / "complete.json"


def arms(kind):
    return [k for k in f.REFLECT if f.family(k) == kind]


def panels():
    if len(set(NAMES)) != EXTRA or set(NAMES) & (
        set(gate.book.TOPICS) | set(f.t.book.TOPICS) | set(f.e.task.TOPICS)
    ):
        raise ValueError("Invalid new aliases")
    lookup = dict(zip(gate.book.TOPICS, NAMES, strict=True))
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, lookup)) + r")\b")
    result = {"training": (f.panel("training"), [])}
    independent = rep.prompts()
    for label, book, questions, cat in (
        ("First", f.t.book, f.t.panel(), read(f.t.x.h.SNAPSHOT)),
        ("Independent", gate.book, gate.panel(), read(gate.h.x.h.SNAPSHOT)),
    ):
        cases = {(q["name"], q["above"]): q for q in questions if q["need"] == "read"}
        for mode in rep.PANELS:
            rows = f.panel(mode) if label == "First" else independent[mode]
            targets = [
                f.e.target(cases[name, (i % 2 == 0) ^ (mode == "reverse")], cat)
                for i, name in enumerate(book.TOPICS)
            ]
            result[label + mode] = (rows, targets)
            if label == "Independent":
                renamed = [
                    (system, pattern.sub(lambda m: lookup[m[0]], question))
                    for system, question in rows
                ]
                result["New names" + mode] = (renamed, targets)
    if len({p for rows, _ in result.values() for p in rows}) != 24 * len(result):
        raise ValueError("Missing or repeated order prompts")
    return result


def config(kind):
    origin = f.config(kind)
    sites = f.checked(kind)["sites"]["strong"]
    if sites != rep.config(kind)["sites"]["strong"]:
        raise ValueError("Changed sites")
    return {
        "version": 1,
        "kind": kind,
        "sites": sites,
        "base": origin["base"],
        "width": origin["width"],
        "parent": origin["parent"],
        "rank": RANK,
        "alpha": ALPHA,
        "strength": STEPS,
        "panels": digest(panels()),
    }


def fit_pair(x, weight, pair):
    """Interpolate paired swaps without changing the response to their midpoint."""
    import torch

    a, b = pair
    if (
        x.ndim != 2
        or len(x) != 2 * EXTRA
        or weight.shape != (b.shape[0], x.shape[1])
        or a.shape != (d.RANK, x.shape[1])
        or b.shape[1] != d.RANK
    ):
        raise ValueError("Incorrect activation dimensions")
    z = x.double()
    code = torch.eye(EXTRA, dtype=z.dtype, device=z.device).repeat_interleave(2, 0)
    code[1::2].neg_()
    left = torch.linalg.solve(z @ z.T, code).T @ z
    error = float((z @ left.T - code).abs().max())
    if not error < 1e-6:
        raise ValueError("Dependent or unstable swap contrasts")
    change = (z[1::2] - z[::2]).float()
    out = (weight.float() @ change.T) + SCALE * (b.float() @ (a.float() @ change.T))
    left = left.to(a)
    right = (out / SCALE).to(b)
    desired = code @ out.double().T
    predicted = SCALE * (z @ left.double().T) @ right.double().T
    err = float((predicted - desired).norm() / desired.norm())
    drift = float((predicted[::2] + predicted[1::2]).norm() / desired.norm())
    if not max(err, drift) < 0.01:
        raise ValueError("Excessive rounding error")
    return (left, right), [error, err, drift]


def expand(source, extra, strength):
    import torch

    if strength not in STEPS.values() or not set(extra) <= set(range(len(source))):
        raise ValueError("Unregistered edit")
    params = []
    for i, (a, b) in enumerate(source):
        if i in extra and strength:
            l, r = extra[i]
            r = strength * r
        else:
            l = a.new_zeros((EXTRA, a.shape[1]))
            r = b.new_zeros((b.shape[0], EXTRA))
        params.append((torch.cat([a, l], 0), torch.cat([b, r], 1)))
    return params


@contextmanager
def positions(layers, ends, indices, *, capture=None, extra=None):
    import torch

    if (capture is None) == (extra is None):
        raise ValueError("Expected one capture or replay")
    rows = torch.arange(len(ends), device=ends.device)
    handles = []

    def save(i):
        def pre(module, args):
            capture[i] = args[0][rows, ends].clone()

        return pre

    def apply(i):
        def post(module, args, out):
            y = out.clone()
            y[rows, ends] += d.adapter(args[0][rows, ends], *extra[i])
            return y

        return post

    try:
        for i in indices:
            projection = layers[i].mlp.down_proj
            handles.append(
                projection.register_forward_pre_hook(save(i))
                if capture is not None
                else projection.register_forward_hook(apply(i))
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


def summarize(outputs, questions, tokens):
    verdict = sorted(set.union(*tokens.values()))
    stats = {}
    for name, logits in outputs.items():
        labels = questions[name][1]
        choices = logits.argmax(1).tolist()
        both = sum(
            choices[2 * i] in tokens[g] and choices[2 * i + 1] in tokens[g]
            for i, g in enumerate(labels)
        )
        stats[name] = {"gaps": f.gaps(logits, verdict), "both": both}
    return stats


def experiment(engine, g, cfg):
    import torch

    kind = cfg["kind"]
    path = f.l.path(f.r.LIFT) if kind == "intact" else f.p.path(f.r.CUT)
    parent = f.r.b.load_adapter(g, path, cfg["parent"], cfg["width"])
    layers = s.n.base.core.layers_of(engine)
    qs = panels()
    batches = {k: f.h.c.batch(engine.tok, group) for k, (group, _) in qs.items()}
    tokens = {
        label: {
            engine.tok.encode(p + label, add_special_tokens=False)[0] for p in ("", " ")
        }
        for label in ("YES", "NO")
    }
    if tokens["YES"] & tokens["NO"]:
        raise ValueError("Ambiguous first action")
    sites = cfg["sites"]

    def measure(b):
        return s.n.base.s.last(engine, b)

    def evaluate(params):
        with d.install(engine, params):
            return {k: measure(v) for k, v in batches.items()}

    def scores(outputs):
        return summarize(outputs, qs, tokens)

    train = batches["training"]
    initial = measure(train)
    reference = evaluate(parent)
    captured = {}
    # Our capture hook runs before the swap at its own layer, after all earlier swaps.
    with d.install(engine, parent):
        with (
            positions(layers, train[1], sites, capture=captured),
            f.h.exchange(engine, sites, train[1]),
        ):
            swapped = {"training": measure(train)}
        for k, batch in batches.items():
            if k != "training":
                with f.h.exchange(engine, sites, batch[1]):
                    swapped[k] = measure(batch)
        if not torch.equal(reference["training"], measure(train)):
            raise ValueError("Swap did not roll back")
    extra = {}
    errors = {}
    for i in sites:
        extra[i], errors[str(i)] = fit_pair(
            captured[i], layers[i].mlp.down_proj.weight, parent[i]
        )
    final = {}
    with d.install(engine, parent):
        for k, batch in batches.items():
            with positions(layers, batch[1], sites, extra=extra):
                final[k] = measure(batch)
    data = {
        "errors": errors,
        "parent": scores(reference),
        "swap": scores(swapped),
        "last": scores(final),
        "edits": {},
    }
    print("Learned exchange", kind, sites, errors, flush=True)
    for key in arms(kind):
        strength = STEPS[key.split("-")[-1]]
        params = expand(parent, extra, strength)
        predicted = evaluate(params)
        dest = f.path(key)
        reloaded = d.export(g, dest, params, alpha=ALPHA)
        replay = evaluate(reloaded)
        if not all(torch.equal(x, replay[k]) for k, x in predicted.items()):
            raise ValueError("Reload changed logits")
        if not torch.equal(initial, measure(train)):
            raise ValueError("Base did not roll back")
        data["edits"][key] = {
            "sha256": checksum(dest),
            "bytes": dest.stat().st_size,
            "scores": scores(replay),
        }
        print(key, dest.stat().st_size, flush=True)
    if not all(torch.equal(x, reference[k]) for k, x in evaluate(parent).items()):
        raise ValueError("Parent did not replay")
    return data


def validate(cfg, data):
    edits = data["edits"]
    if (
        set(edits) != set(arms(cfg["kind"]))
        or len({v["sha256"] for v in edits.values()}) != 4
        or len({v["bytes"] for v in edits.values()}) != 1
        or set(data["errors"]) != set(map(str, cfg["sites"]))
    ):
        raise ValueError("Missing comparisons")
    for vals in data["errors"].values():
        if len(vals) != 3 or not all(
            0 <= v < lim for v, lim in zip(vals, (1e-6, 0.01, 0.01), strict=True)
        ):
            raise ValueError("Invalid interpolation")
    for k, v in edits.items():
        if v["sha256"] != checksum(f.path(k)) or v["bytes"] != f.path(k).stat().st_size:
            raise ValueError("Changed exported factors")
    expected = {"training", *(p + t for p in PANELS for t in rep.PANELS)}
    for values in (
        data["parent"],
        data["swap"],
        data["last"],
        *(v["scores"] for v in edits.values()),
    ):
        if set(values) != expected:
            raise ValueError("Missing catalog")
        for m in values.values():
            if (
                len(m["gaps"]) != 12
                or not all(map(math.isfinite, m["gaps"]))
                or not 0 <= m["both"] <= 12
            ):
                raise ValueError("Invalid reading decisions")


def checked(kind):
    doc = read(marker(kind))
    if doc["config"] != config(kind) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Stale reflection")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run(kind):
    import torch

    cfg = config(kind)
    marker(kind).parent.mkdir(parents=True, exist_ok=True)
    with s.card_focus.deployed(f.MODELS[kind]) as (engine, g), torch.no_grad():
        if checksum(f.model(arms(kind)[0])) != cfg["base"]:
            raise ValueError("Changed base")
        data = experiment(engine, g, cfg)
    if cfg != config(kind):
        raise ValueError("Changed sites or files")
    validate(cfg, data)
    write(marker(kind), {"config": cfg, "data": data, "digest": digest(data)})


def job(kind):
    from campaign import Work

    return Work(
        "order-reflect-" + kind,
        marker(kind),
        ("./torch-run", "order_reflect.py", kind),
        (f.marker(kind), rep.marker(kind)),
    )


def report():
    runs = {k: checked(k) for k in f.MODELS if marker(k).exists()}
    if not runs:
        return []
    lines = [
        "### Does translating an activation exchange directly into weights work?",
        "",
        "We [fitted the exchanged outputs](ACTIVATIONS.md#can-a-weight-change-reproduce-a-paired-activation-swap) at each of the four locally selected sites. The original rank-eight factors remain in place. Twelve new components per layer reproduce a reversal in the two fitted positions of each training pair. All files include the same zero padding outside the four sites. Extra counts additional bytes over the original adapter. Error and midpoint report the largest relative error across sites after rounding.",
        "",
        "| Base | Layers | Rank | Adapter parameters | Extra bytes | Total bytes | Error | Midpoint |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    output = []
    for kind, data in runs.items():
        cfg = config(kind)
        base = "3.22B" if kind == "intact" else "2.69B"
        first = arms(kind)[0]
        size = data["edits"][first]["bytes"]
        parent_path = f.l.path(f.r.LIFT) if kind == "intact" else f.p.path(f.r.CUT)
        lines.append(
            row(
                base,
                ", ".join(map(str, cfg["sites"])),
                RANK,
                f"{RANK * f.h.m.N * (cfg['width'] + d.HIDDEN):,}",
                f"{size - parent_path.stat().st_size:,}",
                f"{size + f.model(first).stat().st_size:,}",
                *(f"{max(v[i] for v in data['errors'].values()):.2%}" for i in (1, 2)),
            )
        )
        for title, result in [
            ("Parent", data["parent"]),
            ("Paired exchange", data["swap"]),
            ("Final position only", data["last"]),
            *((f.FILES[k], v["scores"]) for k, v in data["edits"].items()),
        ]:
            values = []
            for panel in PANELS:
                both = [result[panel + mode] for mode in rep.PANELS]
                gap = mean(abs(x) for m in both for x in m["gaps"])
                values.append(f"{gap:.3f} / {sum(m['both'] for m in both)}")
            output.append(
                row(
                    base,
                    title,
                    f"{mean(map(abs, result['training']['gaps'])):.3f}",
                    *values,
                )
            )
    return [
        *lines,
        "",
        "Training gives the mean absolute order gap. The other cells give that gap and the number of comparisons out of 24 with the right first verdict token in both orders. The paired exchange uses the other prompt. Final position only applies the fitted map to one prompt at the decision token. Exported adapters affect all positions. The new names reuse independent measurements and questions. A consistently wrong decision can give a small gap. Full tool runs score complete actions and citations separately.",
        "",
        "| Base | Intervention | Training | First | Independent | New names |",
        "|---|---|---:|---:|---:|---:|",
        *output,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=f.MODELS)
    run(parser.parse_args().kind)
