"""Compress an observed repeated lookup into one exported rank-four attention edit."""

import math
from functools import cache
from pathlib import Path

import dense_recall_trace as tr
from binding_portable import checksum
from width_study import read

j, s, u = tr.j, tr.s, tr.u
SCRIPT = Path(__file__)
ROOT = tr.root / "files"
DONE = ROOT / "exports.json"
RANK = 4
PENALTY = 0.1
OWN, OTHER, ZERO, CROSS = "self", "irrelevant", "zero", "wide"
ORIGINAL, RESET = "eight", "reset"


def arms(w):
    tr.marker(w)
    return (ZERO, OWN, OTHER) + ((CROSS,) if w == j.NARROW else ())


def key(w, m):
    if m not in (ORIGINAL, RESET, *arms(w)):
        raise ValueError("Unknown edit")
    return w + "-" + m


@cache
def compact_paths(w):
    return u.files(w, u.PACK)


def files(w, m):
    name = key(w, m)
    base, adapter = compact_paths(w)
    return base, adapter if m in (ORIGINAL, RESET) else ROOT / (name + ".gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "layer": read(tr.LOCK)["digest"],
        "sources": {w: read(tr.marker(w))["digest"] for w in j.WIDTHS},
        "projection": checksum(j.b.path_for(j.NARROW)),
        "compact": read(u.DONE)["digest"],
        "alpha": u.ALPHA,
        "rank": RANK,
        "penalty": PENALTY,
    }


def stream(w):
    import numpy as np

    tr.checked(w)
    dim = tr.base.DIMS[w]
    blob = np.memmap(
        tr.marker(w).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(tr.SIZE + len(tr.REPLAY), tr.stride(w) // 4),
    )
    raw = blob[: tr.SIZE]
    cut = tr.STEPS * tr.HEAD
    x = raw[:, :cut].reshape(tr.SIZE, tr.STEPS, tr.HEAD)
    y = raw[:, cut : cut + dim * tr.STEPS].reshape(tr.SIZE, tr.STEPS, dim)
    if not np.isfinite(raw).all() or any(
        not np.array_equal(z[1 : 6 * s.N : 3, -2:], z[2 : 6 * s.N : 3, -2:])
        for z in (x, y)
    ):
        raise ValueError("Unexpected controls or changed prefix")
    return x, y


def design(x, guards):
    import numpy as np

    z = np.vstack((x, guards)).astype(float)
    scale = np.linalg.norm(z, axis=1)
    if not np.isfinite(scale).all() or min(scale) <= 0:
        raise ValueError("Empty feature")
    z /= scale[:, None]
    gram = z @ z.T
    gram.flat[:: len(z) + 1] += PENALTY
    # Only the first rows have nonzero regression targets.
    solve = np.linalg.solve(gram, z)[: len(x)]
    h = z[: len(x)] @ solve.T
    h = (h + h.T) * 0.5
    vals, vec = np.linalg.eigh(h)
    if vals[0] < -1e-7 or vals[-1] > 1 + 1e-7:
        raise ValueError("Unstable ridge projection")
    return solve, scale[: len(x)], vec * np.sqrt(np.maximum(vals, 0))


def factors(plan, delta, rank=RANK):
    import numpy as np

    solve, scale, root = plan
    target = delta.astype(float) / scale[:, None]
    reduced = root.T @ target
    vals, vec = np.linalg.eigh(reduced @ reduced.T)
    if not 0 < rank <= len(vals) or vals[-rank] <= 1e-14:
        raise ValueError("Missing independent directions")
    right = reduced.T @ vec[:, -rank:] / np.sqrt(vals[-rank:])
    left = (target @ right).T @ solve
    if not np.allclose(right.T @ right, np.eye(rank), atol=1e-6):
        raise ValueError("Invalid output basis")
    right *= rank / u.ALPHA
    gain = np.sqrt(np.linalg.norm(left, axis=1) / np.linalg.norm(right, axis=0))
    if not np.all(np.isfinite(gain)) or min(gain) <= 0:
        raise ValueError("Empty factor")
    a, b = (
        np.ascontiguousarray(left / gain[:, None], dtype="<f2"),
        np.ascontiguousarray(right * gain, dtype="<f2"),
    )
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Invalid rounded factor")
    return a, b


def project(values, U):
    mix, _ = j.b.indices()
    if values.shape[1] != j.p.FULL or U.shape != (j.b.CUT * 2, j.b.CUT):
        raise ValueError("Unexpected basis")
    out = j.p.keep(values, 1, j.b.RIGHT)
    k = j.b.LEFT * j.b.CUT
    out[:, k : k + j.b.CUT] = values[:, mix] @ U
    return out


def rows(x, y):
    # Each group consists of short, relevant, irrelevant in that order.
    count = s.N * len(s.ORDER)
    n = len(s.POSITIONS)
    if len(x) != count or len(y) != count:
        raise ValueError("Wrong split")
    short = x[::3, :n].reshape(-1, x.shape[-1])

    def difference(k):
        return (y[k::3, :n].astype(float) - y[::3, :n]).reshape(-1, y.shape[-1])

    return short, difference(1), difference(2)


def error(pair, x, goal):
    import numpy as np

    a, b = pair
    delta = (x @ a.astype(float).T) @ b.astype(float).T * (u.ALPHA / len(a))
    return float(np.square(delta - goal).sum() / np.square(goal).sum())


def fit(w, x, y, wide, U):
    import numpy as np

    n = s.N * len(s.ORDER)
    z, own, other = rows(x[:n], y[:n])
    guards = np.vstack(
        (x[:n:3, -2:].reshape(-1, tr.HEAD), x[n * 2 :].reshape(-1, tr.HEAD))
    )
    plan = design(z, guards)
    weights = {OWN: factors(plan, own), OTHER: factors(plan, other)}
    if w == j.NARROW:
        weights[CROSS] = factors(plan, project(wide, U))
    left, right = weights[OWN]
    weights[ZERO] = left, np.zeros_like(right)
    # The check split first enters here, after fixing every factor.
    held, goal, _ = rows(x[n : 2 * n], y[n : 2 * n])
    stats = {k: [error(v, z, own), error(v, held, goal)] for k, v in weights.items()}
    return weights, stats, own


def names(layer):
    return tuple(f"blk.{layer}.attn_output.weight.lora_{x}" for x in ("a", "b"))


def export(gg, dest, original, label, pair):
    import numpy as np

    matrices = {**original, **dict(zip(names(label), pair, strict=True))}
    if len(matrices) != 34:
        raise ValueError("Unexpected attention adapter")
    tmp = dest.with_suffix(".pending")
    writer = gg.GGUFWriter(str(tmp), "mistral3")
    writer.add_type(gg.GGUFType.ADAPTER)
    writer.add_string(gg.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gg.Keys.Adapter.LORA_ALPHA, u.ALPHA)
    for name, value in matrices.items():
        writer.add_tensor(name, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    rd = gg.GGUFReader(str(tmp))
    got = {q.name: q.data for q in rd.tensors}
    if (
        not j.identical(got, matrices)
        or len(rd.tensors) != 34
        or rd.fields[gg.Keys.Adapter.LORA_ALPHA].contents() != u.ALPHA
        or not all(np.isfinite(z).all() for z in got.values())
    ):
        raise ValueError("Changed adapter after reload")
    sha = checksum(tmp)
    if dest.exists() and sha != checksum(dest):
        raise ValueError("Earlier file differs")
    tmp.replace(dest)
    return sha


def checked(file=DONE, verify=False):
    data = j.c.load(file, config())
    compact = j.c.load(u.DONE, u.config())
    if set(data) != {key(w, m) for w in j.WIDTHS for m in arms(w)}:
        raise ValueError("Missing export")
    for w in j.WIDTHS:
        before = compact[u.key(w, u.PACK)]
        full = compact[u.key(w, u.RESTORE)]
        variants = [data[key(w, m)] for m in arms(w)]
        if len({x["bytes"] for x in variants}) != 1 or len(
            {x["adapter"] for x in variants}
        ) != len(variants):
            raise ValueError("Unmatched or identical exports")
        for m in arms(w):
            info = data[key(w, m)]
            model, adapter = files(w, m)
            if (
                info["model"] != before["model"]
                or info["parameters"]
                != before["parameters"] + RANK * (tr.HEAD + tr.base.DIMS[w])
                or info["bytes"] != model.stat().st_size + adapter.stat().st_size
                or not before["bytes"] < info["bytes"] < full["bytes"]
                or len(info["errors"]) != 2
                or not all(0 <= v < math.inf for v in info["errors"])
                or m == ZERO
                and info["errors"] != [1.0, 1.0]
                or verify
                and info["adapter"] != checksum(adapter)
            ):
                raise ValueError("Invalid file or measurement")
    return data


def run():
    import bit_tensors

    if DONE.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    gg = bit_tensors.library()
    cfg = config()
    selected = tr.selected()["site"]
    U = j.directions(gg)
    result = {}
    wide = None
    for w in (j.WIDE, j.NARROW):
        x, y = stream(w)
        weights, stats, target = fit(w, x, y, wide, U)
        if w == j.WIDE:
            wide = target
        ref = tr.config(w)["base"]
        paths = files(w, ORIGINAL)
        s.a.verify(ref, paths)
        orig = gg.GGUFReader(str(paths[1]))
        original = {q.name: q.data.copy() for q in orig.tensors}
        u.verify(
            j.load(gg, u.files(w, u.RESTORE)[1]),
            original,
            orig.fields[gg.Keys.Adapter.LORA_ALPHA].contents(),
        )
        for m in arms(w):
            model, dest = files(w, m)
            sha = export(gg, dest, original, selected, weights[m])
            result[key(w, m)] = {
                "model": ref["model"],
                "adapter": sha,
                "bytes": model.stat().st_size + dest.stat().st_size,
                "parameters": ref["parameters"] + sum(v.size for v in weights[m]),
                "errors": stats[m],
            }
            print(
                "Verified rank-four export",
                w,
                m,
                stats[m],
                result[key(w, m)]["bytes"],
                flush=True,
            )
    j.c.save(DONE, cfg, result, lambda f: checked(f, True))


def job():
    from campaign import Work

    return Work(
        "distill-short-fit",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--short-fit"),
        tuple(tr.marker(w) for w in j.WIDTHS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
