"""Find channels whose response to a changed clue aligns with a verified teacher contrast."""

import math

import dense_deduction as t
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read


def config():
    return {
        "version": 1,
        "model": t.d.packed(),
        "discovery": read(t.marker(t.TRAIN))["digest"],
        "teacher": read(t.teacher.DONE)["fit"],
        "fraction": t.RATIO,
        "channels": t.N,
        "seed": t.SEED,
        "training": t.g.identity("fit"),
    }


def choose(effects, n=t.N):
    """Balance positive and negative gains and discount unstable channels."""
    import numpy as np

    if (
        effects.ndim != 2
        or effects.shape[0] < 2
        or n <= 0
        or n % 2
        or n > effects.shape[1]
        or not np.isfinite(effects).all()
    ):
        raise ValueError("Invalid effects")
    mean = effects.mean(axis=0)
    se = effects.std(axis=0, ddof=1) / math.sqrt(len(effects))
    selected = np.zeros(len(mean), dtype="i1")
    for sign in (1, -1):
        ids = np.flatnonzero(sign * mean > 0)
        if len(ids) < n // 2:
            raise ValueError("Missing sign support")
        score = sign * mean[ids] - se[ids]
        selected[ids[np.argsort(-score, kind="stable")[: n // 2]]] = sign
    return selected


def assess(effects, n=t.N):
    import numpy as np

    folds = []
    for i in range(len(effects)):
        change = choose(np.delete(effects, i, 0), n)
        folds.append(float(effects[i] @ change) * t.RATIO)
    chosen = choose(effects, n)
    return chosen, {
        "held": folds,
        "mean": sum(folds) / len(folds),
        "full": float((effects @ chosen).mean()) * t.RATIO,
    }


def interaction(features, directions):
    # A-B is the clue change when it matters. C-D is the identical clue change under a stable rule.
    if (
        features.ndim != 3
        or features.shape[1] != 4
        or features[:, 0].shape != directions.shape
    ):
        raise ValueError("Missing quartet")
    return (
        ((features[:, 0] - features[:, 1]) - (features[:, 2] - features[:, 3]))
        * directions
        / 2
    )


def map_sites(gg, tables, data, trace):
    import numpy as np

    questions = t.rows(t.TRAIN)
    groups = t.verified("fit")
    if len(groups) < 4:
        raise ValueError("Insufficient teacher quartets")
    answers = t.teacher.responses("fit")
    ids = np.array(groups)[:, None] * 4 + np.arange(4)

    def letter(i):
        choice = answers[i]["answer"]
        if choice != questions[i].gold or len(choice) != 1 or not "A" <= choice <= "Z":
            raise ValueError("Unverified answer")
        return data["letters"][ord(choice) - 65]

    tokens = np.array([[letter(i) for i in group] for group in ids])
    if any(a == b or c != d or c in (a, b) for a, b, c, d in tokens):
        raise ValueError("Not a flip with matched controls")
    table = tables[t.d.bits.VOCAB]
    alphabet = table.data.reshape(131072, -1)[tokens[:, :2].ravel()]
    rows = gg.dequantize(alphabet, table.tensor_type).reshape(-1, 2, t.DIM)
    scale = tables["output_norm.weight"].data.ravel()
    # Hold normalization common across each quartet to avoid attributing it to a channel.
    last = trace[ids, 25, t.W :].astype("d")
    rms = np.sqrt((last**2).mean(axis=2) + 1e-5).mean(axis=1, keepdims=True)
    axes = ((rows[:, 0] - rows[:, 1]) * scale / rms).astype("f")
    selected = []
    stats = []
    for i in range(26):
        down = tables[f"blk.{i}.ffn_down.weight"]
        if down.tensor_type.name != "Q3_K":
            raise ValueError("Unexpected down projection")
        projection = np.zeros((len(axes), t.W), dtype="f")
        raw = down.data.reshape(t.DIM, -1)
        for start in range(0, t.DIM, 384):
            buf = gg.dequantize(raw[start : start + 384], down.tensor_type)
            projection += axes[:, start : start + 384] @ buf
        h = trace[ids, i, : t.W].astype("d")
        change, summary = assess(interaction(h, projection))
        selected.append(change)
        stats.append(summary)
        print("Measured", i + 1, "of 26", flush=True)
    site = max(range(26), key=lambda i: stats[i]["mean"])
    return site, selected[site], stats


def adjusted(raw, signs):
    """Edit only the half-precision superblock multipliers using symmetric representable steps."""
    import numpy as np

    if (
        raw.dtype != np.uint8
        or raw.ndim != 2
        or raw.shape[1] != 1320
        or len(signs) != len(raw)
        or not np.isin(signs, (-1, 1)).all()
    ):
        raise ValueError("Wrong row layout")
    out = raw.copy(order="C")
    scales = out.reshape(len(raw), 12, 110)[:, :, 108:].view("<f2")[:, :, 0]
    x = scales.astype("f")
    # The larger-magnitude endpoint can be in the next exponent bin.
    # Round that endpoint first, then reflect its displacement about x.
    step = (x * (1 + t.RATIO)).astype("<f2").astype("f") - x
    target = x + signs[:, None] * step
    scales[:] = target
    if not np.isfinite(target).all() or not np.array_equal(scales, target):
        raise ValueError("Unmatched rounded row movement")
    return out


def export(gg, tables, site, selection):
    import numpy as np

    key = f"blk.{site}.ffn_up.weight"
    tensor = tables[key]
    if tensor.tensor_type.name != "Q3_K" or tensor.data.size != t.W * 1320:
        raise ValueError("Wrong up matrix")
    ids = np.flatnonzero(selection)
    signs = selection[ids]
    shuffled = np.random.default_rng(t.SEED).permutation(signs)
    variants = (signs, -signs, shuffled)
    raw = tensor.data.reshape(t.W, 1320)[ids]
    base = gg.dequantize(raw, tensor.tensor_type).astype("d")
    files = {}
    energy = []
    for k, arm in zip(t.SAVED, variants, strict=True):
        changed = adjusted(raw, arm)
        delta = gg.dequantize(changed, tensor.tensor_type).astype("d") - base
        if not np.all(np.sum(delta**2, axis=1) > 0):
            raise ValueError("No effect on selected row")
        energy.append(float(np.sum(delta**2)))
        patches = {
            int(tensor.data_offset) + int(j) * 1320: row
            for j, row in zip(ids, changed, strict=True)
        }
        files[k] = t.d.bits.c.w.copy_changed(t.model(t.BASE), t.model(k), patches)
        reload = {v.name: v for v in gg.GGUFReader(str(t.model(k))).tensors}
        if not np.array_equal(reload[key].data.reshape(t.W, 1320)[ids], changed):
            raise ValueError("Deployment changed selected rows")
        print("Reloaded", k, flush=True)
    return files, energy, [[int(j), 1.0 + t.RATIO * int(selection[j])] for j in ids]


def records(file=t.FIT):
    doc = read(file)
    data = doc["data"]
    site = data["site"]
    gains = data["gains"]
    ids = [j for j, _ in gains]
    energies = data["energy"]
    stats = data["sites"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or len(stats) != 26
        or site != max(range(26), key=lambda i: stats[i]["mean"])
        or len(ids) != t.N
        or ids != sorted(set(ids))
        or not 0 <= ids[0] <= ids[-1] < t.W
        or sorted(x for _, x in gains)
        != [1 - t.RATIO] * (t.N // 2) + [1 + t.RATIO] * (t.N // 2)
        or set(data["files"]) != set(t.SAVED)
        or len(set(data["files"].values()) | {t.d.packed()["model"]}) != 4
        or any(t.model(k).stat().st_size != t.d.packed()["bytes"] for k in t.SAVED)
        or len(energies) != 3
        or not all(
            0 < e < math.inf and math.isclose(e, energies[0], rel_tol=1e-7)
            for e in energies
        )
    ):
        raise ValueError("Invalid deployment or controls")
    count = len(t.verified("fit"))
    for row in stats:
        if (
            len(row["held"]) != count
            or not all(map(math.isfinite, [row["mean"], row["full"], *row["held"]]))
            or row["mean"] != sum(row["held"]) / len(row["held"])
        ):
            raise ValueError("Missing discovery folds")
    return data


def run():
    import numpy as np

    import bit_tensors

    if t.FIT.exists():
        records()
        return
    data = t.checked(t.TRAIN)
    cfg = config()
    if checksum(t.model(t.BASE)) != cfg["model"]["model"]:
        raise ValueError("Wrong base")
    gg = bit_tensors.library()
    tables = {v.name: v for v in gg.GGUFReader(str(t.model(t.BASE))).tensors}
    trace = np.memmap(
        t.TRACE, dtype="<f4", mode="r", shape=(len(t.rows(t.TRAIN)), 26, t.W + t.DIM)
    )
    site, selection, stats = map_sites(gg, tables, data, trace)
    files, energy, gains = export(gg, tables, site, selection)
    result = {
        "site": site,
        "sites": stats,
        "files": files,
        "energy": energy,
        "gains": gains,
    }
    if (
        cfg != config()
        or checksum(t.model(t.BASE)) != cfg["model"]["model"]
        or t.checked(t.TRAIN) != data
    ):
        raise ValueError("Changed calibration inputs")
    temp = t.FIT.with_suffix(".pending")
    write(temp, {"config": cfg, "data": result, "digest": digest(result)})
    records(temp)
    temp.replace(t.FIT)


if __name__ == "__main__":
    run()
