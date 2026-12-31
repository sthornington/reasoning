"""Measure the actual folded projections separately from isolated residual reads."""

import math
from pathlib import Path
from statistics import fmean

import dense_stream_fold as fold
from binding_portable import checksum
from followups import row
from width_study import read

p, c, r, plan = fold.p, fold.c, fold.recon, fold.plan
DONE = fold.ROOT / "projections.json"
FREE, ORACLE = "unrestricted", "missing"
MODES = (*fold.EDITS, FREE, ORACLE)
NAMES = tuple(name for i in range(51) for name in fold.keys(i))
START = "**Did the paired signal survive the rank-eight weight edit?**"


def config():
    return {
        "driver": checksum(Path(__file__)),
        "fit": checksum(Path(fold.__file__)),
        "reconstruct": checksum(Path(r.__file__)),
        "selection": plan.config(),
        "exports": {k: read(fold.marker(k))["digest"] for k in fold.LAYOUTS},
        "source": read(p.DONE)["digest"],
    }


def design(raw, gain, eps, j):
    import numpy as np

    full = plan.reads(raw, gain, eps)
    x = p.keep(plan.reads(raw, gain, eps, j), 1, j)
    removed = full[:, j * plan.CUT : (j + 1) * plan.CUT]
    restricted = p.keep(full[512:], 1, j)

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    ratio = dot(x[512:], restricted) / dot(restricted, restricted)
    if not np.allclose(x[512:], restricted * ratio[:, None], rtol=1e-10, atol=1.0e-11):
        raise ValueError("Incorrect normalization ratio")
    pred = r.solve(*r.stack(x[:512], removed[:512], r.TRUE), x[512:])
    return x[512:], removed[512:], ratio, pred


def update(x, tables, key):
    import numpy as np

    a, b = (tables[key + ".lora_" + letter] for letter in ("a", "b"))
    if (
        a.shape != (fold.K, x.shape[1])
        or b.ndim != 2
        or b.shape[1] != fold.K
        or a.dtype != np.float16
        or b.dtype != np.float16
    ):
        raise ValueError("Incorrect stored factors")
    return (x @ a.astype(float).T) @ b.astype(float).T


def target(full, missing, scale):
    return full - (full - missing) * scale[:, None]


def measure(gg, t, whole, names, adj, k, records):
    import numpy as np

    name = t.name
    other = names[name]
    if t.tensor_type != other.tensor_type or not p.matches(
        t.data, other.data, -1, p.EXPECTED[k]
    ):
        raise ValueError("A different quantized block survived")
    x, y, scale, pred = records
    columns = fold.columns(gg, t, p.EXPECTED[k]).astype(float)
    missing = y @ columns.T
    delta = target(whole, missing, scale)
    small = gg.dequantize(other.data.reshape(len(columns), -1), other.tensor_type)
    check = [0, 63, 127, 191, 255]
    if not np.allclose(
        whole[check] - delta[check],
        x[check] @ small.astype(float).T,
        rtol=1.0e-8,
        atol=1.0e-9,
    ):
        raise ValueError("Mask does not reproduce stored cut")
    out = {
        FREE: r.recovered(delta, pred @ columns.T),
        ORACLE: r.recovered(delta, missing),
    }
    for arm in fold.EDITS:
        fitted = update(x, adj[arm], name)
        if arm == fold.ZERO and np.any(fitted):
            raise ValueError("Nonzero replay")
        out[arm] = r.recovered(delta, fitted)
    return out


def decisions(tables):
    if set(tables) != set(fold.LAYOUTS):
        raise ValueError("Both layouts are required")
    paired = capacity = True
    normalized = False
    for table in tables.values():
        for col in range(4, 8):
            best = table[r.TRUE][col]
            paired &= best > max(table[v][col] for v in (fold.ZERO, r.STATE, r.SHAM))
            capacity &= table[FREE][col] - best >= 0.05
            normalized |= table[ORACLE][col] < 0.95
    return [paired, capacity, normalized]


def summary(results):
    if set(results) != set(fold.LAYOUTS) or len(set(NAMES)) != 127:
        raise ValueError("Incomplete layout or projection list")
    tables = {}
    for k, entries in results.items():
        if set(entries) != set(NAMES) or any(
            set(values) != set(MODES)
            or values[fold.ZERO] != [0.0] * 8
            or any(
                len(v) != 8 or not all(math.isfinite(x) and x <= 1 for x in v)
                for v in values.values()
            )
            for values in entries.values()
        ):
            raise ValueError("Incomplete measurements")
        tables[k] = {
            mode: [fmean(entries[name][mode][i] for name in NAMES) for i in range(8)]
            for mode in MODES
        }
    return tables, decisions(tables)


def checked(path=DONE):
    data = c.load(path, config())
    if data["decision"] != summary(data["measurements"])[1]:
        raise ValueError("Selection changed")
    return data


def inventory(gg):
    cuts, adapters = {}, {}
    for k in fold.LAYOUTS:
        p.verify(k)
        fold.checked(k)
        model = gg.GGUFReader(str(p.paths(k)[0]))
        cuts[k] = {t.name: t for t in model.tensors}
        adapters[k] = {}
        for mode in fold.EDITS:
            q = gg.GGUFReader(str(fold.paths(k, mode)[1]))
            if float(q.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != fold.K:
                raise ValueError("Unexpected scaling")
            adapters[k][mode] = {t.name: t.data for t in q.tensors}
    return cuts, adapters


def run():
    import numpy as np

    import bit_tensors

    if DONE.exists():
        return checked()
    cfg = config()
    c.checked()
    c.verify_source()
    gg = bit_tensors.library()
    cuts, adapters = inventory(gg)
    q = gg.GGUFReader(str(c.BASE))
    source = {t.name: t for t in q.tensors}
    eps = float(q.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    data = np.memmap(c.BINARY, dtype="<f4", mode="r", shape=(768, c.trace.STRIDE // 4))
    out = {k: {} for k in fold.LAYOUTS}
    for i, g in enumerate(plan.gains(q)[:-1]):
        raw = data[:, i * plan.FULL : (i + 1) * plan.FULL]
        full = plan.reads(raw[512:], g, eps)
        records = {k: design(raw, g, eps, p.EXPECTED[k]) for k in fold.LAYOUTS}
        for name in fold.keys(i):
            t = source[name]
            matrix = gg.dequantize(t.data.reshape(int(t.shape[1]), -1), t.tensor_type)
            whole = full @ matrix.astype(float).T
            del matrix
            for k in fold.LAYOUTS:
                out[k][name] = measure(
                    gg, t, whole, cuts[k], adapters[k], k, records[k]
                )
        if i % 5 == 0:
            print("Checked both cuts at read", i + 1, flush=True)
    passed = summary(out)[1]
    if config() != cfg:
        raise ValueError("Changed during scoring")
    c.save(DONE, cfg, {"measurements": out, "decision": passed}, checked)
    print("Verified all 254 projections", passed, flush=True)


def report():
    if not DONE.exists():
        return []
    out = checked()["measurements"]
    tables, (paired, capacity, norm) = summary(out)
    rows, worse = [], []
    for k in fold.LAYOUTS:
        for mode in MODES:
            rows.append(
                row(p.EXPECTED[k], mode, *(f"{100 * v:.3f}" for v in tables[k][mode]))
            )
            worse.append(
                row(
                    p.EXPECTED[k],
                    mode,
                    *(sum(x[mode][j] < 0 for x in out[k].values()) for j in range(8)),
                )
            )
    flags = ["yes" if q else "no" for q in (paired, capacity, norm)]
    cols = "| Group | Fit | Prompt | Half | End | Tool | Prompt change | Half change | End change | Tool change |"
    sep = "|---:|---|" + "---:|" * 8
    return [
        START
        + " [Score the reopened weight factors](ACTIVATIONS.md#does-the-paired-advantage-survive-projection-through-the-stored-weights). Values show percent of squared projection error removed, averaging 127 projections. Missing supplies the exact omitted term with the reduced denominator on surviving columns. Unrestricted uses the full paired predictor. Each layer has intact upstream inputs. This is a calculation on stored weights with double precision arithmetic.",
        "",
        cols,
        sep,
        *rows,
        "",
        f"Counts below show projections with larger error than the cut. Paired leads on all eight changes, {flags[0]}. Unrestricted gains five points on all eight, {flags[1]}. Normalization requires a separate check, {flags[2]}.",
        "",
        cols,
        sep,
        *worse,
        "",
    ]


def jobs():
    from campaign import Work

    yield Work(
        "stream-projections",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--stream-projections"),
        (p.DONE, r.DONE, c.SEEN, *(fold.marker(k) for k in fold.LAYOUTS)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
