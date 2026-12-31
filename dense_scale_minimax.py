"""Minimize the worst layer response to deleting sets of channels at fixed cost."""

import math
import sys
from pathlib import Path

import dense_scale_memory as prior
from binding_portable import checksum
from width_study import read

f, j, z, pos, d, c = prior.f, prior.j, prior.z, prior.pos, prior.d, prior.c
ROOT = prior.ROOT / "minimax"
SCRIPT = Path(__file__)
READY = ROOT / "selection.json"
TEST = ROOT / "held.json"
ADAPTED = (0, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 20, 22)
CLASSES = ADAPTED, tuple(k for k in f.LAYERS if k not in ADAPTED)
CUTS = prior.CUTS
RADIUS = 6
LIMIT = max(CUTS) + RADIUS
LAYOUT = {
    f"{method}{n}": (method, n) for n in CUTS for method in ("joint", "sum", "rotate")
}
ARMS = tuple(LAYOUT)
REFS = tuple(f"residual{n}" for n in CUTS)


def order(mask):
    scores = mask["scores"]["residual"]
    ids = sorted(range(f.GROUPS), key=lambda i: (scores[i], i))
    if any(sorted(ids[n:]) != mask["keep"][m] for n, m in zip(CUTS, REFS, strict=True)):
        raise ValueError("Uniform reference changed")
    return ids


def optimize(costs, quota):
    """Find the exact bottleneck first, then minimize total at the fixed threshold."""
    if not costs or any(not layer for layer in costs):
        raise ValueError("No feasible counts")
    if any(
        len(v) != 4 or not all(math.isfinite(x) and x >= 0 for x in v)
        for layer in costs
        for v in layer.values()
    ):
        raise ValueError("Bad view loss")
    best = {0: 0.0}
    for layer in costs:
        newer = {}
        for n, v in layer.items():
            for prev, w in best.items():
                if prev + n <= quota:
                    newer[prev + n] = min(newer.get(prev + n, math.inf), max(w, *v))
        best = newer
    if quota not in best:
        raise ValueError("Unattainable budget")
    threshold = best[quota]
    paths = {0: (0.0, ())}
    for layer in costs:
        choices = {}
        for n, v in layer.items():
            if max(v) > threshold:
                continue
            for prev, (total, history) in paths.items():
                if prev + n <= quota:
                    key = prev + n
                    candidate = (total + sum(v), (*history, n))
                    if key not in choices or candidate < choices[key]:
                        choices[key] = candidate
        paths = choices
    return paths[quota][1]


def allocate(rows):
    plan = {}
    for n in CUTS:
        for kind in ("joint", "sum", "rotate"):
            result = [None] * len(f.LAYERS)
            for group in CLASSES:
                if kind == "rotate":
                    counts = [plan[f"joint{n}"][k] for k in group]
                    h = len(group) // 2
                    counts = counts[h:] + counts[:h]
                else:
                    costs = [
                        {
                            i: rows[k][kind][i - 1]
                            for i in range(n - RADIUS, n + RADIUS + 1)
                        }
                        for k in group
                    ]
                    counts = optimize(costs, n * len(group))
                if (
                    sum(counts) != n * len(group)
                    or max(abs(i - n) for i in counts) > RADIUS
                ):
                    raise ValueError("Wrong class budget")
                for k, value in zip(group, counts, strict=True):
                    result[k] = value
            plan[kind + str(n)] = result
    return plan


def configuration(held):
    cfg = {
        "driver": checksum(SCRIPT),
        "projections": checksum(prior.SCRIPT),
        "activation": checksum(f.SCRIPT),
        "ordering": read(prior.READY)["digest"],
        "split": read(z.marker(z.HELD if held else z.FIT))["digest"],
        "parent": d.original("padded")[1],
    }
    if held:
        cfg["selection"] = read(READY)["digest"]
        cfg["baseline"] = read(prior.TEST)["digest"]
    return cfg


def checked(file=READY):
    data = j.c.load(file, configuration(False))
    rows = data["rows"]
    if len(rows) != len(f.LAYERS) or any(
        not 0 <= v["restore"] <= 2e-6
        or any(len(v[t]) != LIMIT for t in ("joint", "sum"))
        for v in rows
    ):
        raise ValueError("Incomplete selection")
    if data["plan"] != allocate(rows):
        raise ValueError("Allocation changed")
    return data


def tested(file=TEST):
    data = j.c.load(file, configuration(True))
    if len(data) != len(f.LAYERS):
        raise ValueError("Missing layers")
    for row in data:
        if (
            not 0 <= row["restore"] <= 2e-6
            or set(row["loss"]) != {*ARMS, *REFS}
            or any(
                len(y) != 4 or any(not math.isfinite(v) or v < 0 for v in y)
                for y in row["loss"].values()
            )
        ):
            raise ValueError("Incomplete held panel")
    return data


def scores(original, changed):
    import numpy as np

    diff = changed - original

    def energy(x):
        return np.einsum("...ij,...ij->...", x, x, dtype=np.float64)

    views = []
    for task in pos.TASKS:
        for parts in pos.conditions(task):
            values = []
            for a, b in parts:
                ref = original[a] if b is None else original[a] - original[b]
                delta = diff[:, a] if b is None else diff[:, a] - diff[:, b]
                if not energy(ref) > 0:
                    raise ValueError("Uninformative view")
                values.append(energy(delta) / energy(ref))
            views.append(np.mean(values, axis=0))
    out = np.stack(views, axis=1)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite intervention")
    return out


def evaluate(x, total, gain, eps, ids, counts):
    import numpy as np

    parent = x + total.sum(axis=0)

    def norm(value):
        return prior.normalize(value, gain, eps)

    original = norm(parent)
    accum = np.cumsum(total[ids[: max(counts)]], axis=0)
    erased = accum[[n - 1 for n in counts]]
    remnant = parent - erased
    restored = norm(remnant + erased)
    restore = float(
        np.linalg.norm(restored - original, axis=-1).max()
        / np.linalg.norm(original, axis=-1).max()
    )
    if not 0 <= restore <= 2e-6:
        raise ValueError("Unstable inverse")
    return scores(original, norm(remnant)), restore


def run(held):
    import numpy as np

    import bit_tensors

    target = TEST if held else READY
    verify = tested if held else checked
    if target.is_file():
        return verify()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = configuration(held)
    split = z.HELD if held else z.FIT
    z.checked(split, verify=True)
    masks = prior.checked()
    if held:
        plan = checked()["plan"] | {
            m: [n] * len(f.LAYERS) for m, n in zip(REFS, CUTS, strict=True)
        }
        prev = prior.tested()
    gg = bit_tensors.library()
    _, ref, files = d.original("padded")
    f.r.t.a.verify(ref, files)
    base, adapter = (gg.GGUFReader(str(p)) for p in files)
    ab = {v.name: v.data for v in adapter.tensors}
    tab = {v.name: v for v in base.tensors}
    if (
        adapter.fields["adapter.lora.alpha"].contents() != 2
        or tuple(
            sorted(d.site(k) for k in ab if k.endswith(f.a.A) and d.site(k) in f.LAYERS)
        )
        != ADAPTED
    ):
        raise ValueError("Changed adapter locations")
    eps = float(base.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    rows = []
    for k in f.LAYERS:
        ids = order(masks[k])
        x = pos.inputs(k, split)
        total, raw = f.contributions(gg, tab, ab, k, x, eps)
        del raw
        gain = tab[f"blk.{k + 1}.attn_norm.weight"].data.ravel()
        counts = [v[k] for v in plan.values()] if held else list(range(1, LIMIT + 1))
        actual, err = evaluate(x, total, gain, eps, ids, counts)
        if held:
            out = dict(zip(plan, actual.tolist(), strict=True))
            if any(
                not math.isclose(sum(out[m]) / 4, prev[k][m][0], rel_tol=2e-5)
                for m in REFS
            ):
                raise ValueError("Held uniform reference disagrees")
            rows.append({"loss": out, "restore": err})
        else:
            parent = x + total.sum(axis=0)
            baseline = prior.normalize(parent, gain, eps)
            single = scores(baseline, prior.normalize(parent - total, gain, eps))
            if not np.allclose(
                single.mean(axis=1),
                masks[k]["scores"]["residual"],
                rtol=2e-6,
                atol=1e-12,
            ):
                raise ValueError("Individual ranking changed")
            sums = single[ids[:LIMIT]].cumsum(axis=0)
            rows.append(
                {"joint": actual.tolist(), "sum": sums.tolist(), "restore": err}
            )
        del total
        print("Verified deletion curve", split, k, flush=True)
    f.r.t.a.verify(ref, files)
    j.c.save(
        target, cfg, rows if held else {"rows": rows, "plan": allocate(rows)}, verify
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] not in (["fit"], ["held"]):
            raise ValueError("Unknown split")
        run(sys.argv[1] == "held")
