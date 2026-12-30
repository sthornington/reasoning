"""Freeze the cross-domain winner and export rank-matched independent updates."""

from pathlib import Path

import dense_interior_tools as tools
import dense_predict_map as m
from binding_portable import checksum
from width_study import read

f, p, t, net, study = m.f, m.p, m.t, m.net, m.study
ROOT = m.ROOT
DONE = ROOT / "trained.json"
ARMS = (f.TRANSFER, f.SCORE, f.SHUFFLE, f.REVERSE)
COMBINED = (tools.PAD, *ARMS)


def path(key, tool=False):
    if key not in (COMBINED if tool else ARMS):
        raise ValueError("Invalid prediction file")
    return ROOT / (key + ("-tools" if tool else "") + ".gguf")


def setup():
    return {
        "source": checksum(Path(__file__)),
        "map": read(m.DONE)["digest"],
        "baseline": read(f.DONE)["digest"],
        "tool": tools.layout(),
        "selection": m.checked()["winner"],
    }


def keys(layer):
    return tuple(f"blk.{layer}.ffn_down.weight.lora_{s}" for s in ("a", "b"))


def fit_layer(h, coords, scores, layer, mode):
    import numpy as np

    x = m.features(h, layer)
    branch = h[:, layer * net.DIM : (layer + 1) * net.DIM].astype("d")
    rot, targets, meta = f.align(coords, t.joint(branch), scores)
    g = p.t.fit.feature(study.GUARD, layer)
    z, scale = m.design(x, g, mode)
    stacked = np.column_stack([targets[k] for k in ARMS])
    weights = m.ridge(z, stacked) / scale[:, None]
    if not np.isfinite(weights).all() or np.max(abs(g @ weights)) > 1e-6:
        raise ValueError("Protection mismatch")
    a, b = keys(layer)
    updates, checks = {}, {}
    for k, w in zip(ARMS, np.split(weights, len(ARMS), axis=1), strict=True):
        u = np.ascontiguousarray(w.T, dtype="<f2")
        if not np.isfinite(u).all() or not u.any():
            raise ValueError("Invalid factor")
        updates[k] = {a: u, b: np.ascontiguousarray(rot.T, dtype="<f2")}
        coeff = u.astype("d").T
        checks[k] = {
            "error": float(
                np.linalg.norm(x @ coeff - targets[k]) / np.linalg.norm(targets[k])
            ),
            "guard": float(np.max(abs(g @ coeff))),
        }
    return updates, checks, meta


def combine(old, edit, layer):
    import numpy as np

    a, b = keys(layer)
    if not {a, b} <= set(old) or edit and set(edit) != {a, b}:
        raise ValueError("Missing tool or edit tensors")
    joined = tools.old.join({a: old[a], b: old[b]}, edit, {a, b})
    for offset, rank, source in ((0, 4, old), (4, 8, edit)):
        if not source:
            continue
        part = slice(offset, offset + rank)
        if not np.array_equal(joined[a][part], source[a]) or not np.array_equal(
            joined[b][:, part] / (tools.old.RANK // rank), source[b]
        ):
            raise ValueError("Unmatched edit strength")
    return {**old, **joined}


def checked(file=DONE):
    layer, _ = m.checked()["winner"]
    data = study.load(file, setup())
    for kind, order, tool in (("solo", ARMS, False), ("tools", COMBINED, True)):
        meta = data[kind]
        if (
            set(meta) != set(order)
            or len({z["sha256"] for z in meta.values()}) != len(order)
            or len({z["bytes"] for z in meta.values()}) != 1
        ):
            raise ValueError("Unmatched conditions")
        for key, rec in meta.items():
            src = path(key, tool)
            if (
                src.stat().st_size != rec["bytes"]
                or checksum(src) != rec["sha256"]
                or not tool
                and (
                    rec["params"] != (net.DIM + net.WIDTHS[layer]) * t.K
                    or not 0 <= rec["error"] < 10
                    or not 0 <= rec["guard"] < 1
                )
            ):
                raise ValueError("Inconsistent student update")
    return data


def run():
    if DONE.exists():
        return checked()
    import numpy as np

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    cfg = setup()
    gg = bit_tensors.library()
    f.checked()
    inputs = m.training()[:3]
    original = fit_layer(*inputs, *m.REFERENCE)[0]
    for k in ARMS:
        saved = load(gg, f.path(k))
        if set(original[k]) != set(saved) or any(
            not np.array_equal(original[k][key], saved[key]) for key in saved
        ):
            raise ValueError("Failed exact layer 20 replay")
    layer, mode = cfg["selection"]
    updates, checks, data = fit_layer(*inputs, layer, mode)
    old = load(gg, tools.path(tools.RESET))
    for kind, order, tool in (("solo", ARMS, False), ("tools", COMBINED, True)):
        records = {}
        for k in order:
            src = path(k, tool)
            mats = combine(old, updates.get(k, {}), layer) if tool else updates[k]
            save_adapter(gg, src, mats, len(mats))
            records[k] = {
                **({} if tool else checks[k]),
                "params": sum(x.size for x in mats.values()),
                "bytes": src.stat().st_size,
                "sha256": checksum(src),
            }
        data[kind] = records
    study.save(DONE, cfg, data, checked)
    print("Verified layer 20 and saved layer", layer, mode, flush=True)


def job():
    from campaign import Work

    return Work(
        "predict-fit",
        DONE,
        ("./torch-run", "dense_predict_fit.py"),
        (m.DONE, tools.marker(tools.RESET)),
    )


if __name__ == "__main__":
    run()
