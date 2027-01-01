"""Refit the missing attention writes inside the remaining Q4_K projections."""

import hashlib
import math
import shutil
from contextlib import ExitStack
from pathlib import Path

import dense_three_gqa as g
import dense_three_refold_trace as trace
import ffn_residual as quant
from binding_portable import checksum
from width_study import read

ROOT = trace.ROOT
SCRIPT = Path(__file__)
READY = ROOT / "models.json"
BASE, END, ALL, RESET = ORDER = ("selected", "end", "throughout", "restore")
CUTS = (END, ALL)
RIDGE = 0.05
OUTPUTS = tuple(f"blk.{i}.attn_output.weight" for i in range(g.D))
METRICS = ("short_end", "short_prefix", "tool_end", "tool_prefix")
M = g.Q * g.G // 2


def split():
    import numpy as np

    tr = g.tr
    start = tr.REASON + tr.STOP
    short = np.arange(tr.REASON - 384, tr.REASON)
    tools = np.arange(start + 180, tr.N)
    train = np.setdiff1d(np.arange(tr.N), np.r_[short, tools])
    if (len(train), len(short), len(tools)) != (1428, 384, 60):
        raise ValueError("Expected reserved questions and six evidence subjects")
    return train, short, tools


def correction(x, y, ridge=RIDGE):
    import numpy as np

    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not 0 < ridge <= 1:
        raise ValueError("Bad regression shapes")
    gram = (x.T @ x).astype("d")
    penalty = float(gram.trace()) * ridge / len(gram)
    if not 0 < penalty < math.inf:
        raise ValueError("Missing retained signal")
    gram.flat[:: len(gram) + 1] += penalty
    weight = np.linalg.solve(gram, (x.T @ y).astype("d")).T
    if not np.isfinite(weight).all():
        raise ValueError("Nonfinite regression")
    return np.ascontiguousarray(weight, dtype="f4")


def rows(x, index, arm):
    if arm == END:
        return x[index, -1]
    if arm == ALL:
        return x[index].reshape(-1, x.shape[-1])
    raise ValueError("Unknown position selection")


def errors(x, target, indexes, weight):
    import numpy as np

    out = []
    for idx in indexes:
        for sl in (slice(-1, None), slice(None, -1)):
            inputs = x[idx, sl].reshape(-1, x.shape[-1])
            correct = target[idx, sl].reshape(-1, target.shape[-1])
            diff = inputs @ weight.T - correct
            den = np.sum(correct**2, dtype="d")
            if not den > 0:
                raise ValueError("No attention energy")
            out.append(float(np.sum(diff**2, dtype="d") / den))
    if not all(math.isfinite(v) and v >= 0 for v in out):
        raise ValueError("Invalid held error")
    return out


def check_endpoints(states, prior):
    import numpy as np

    if (
        states.shape[:2] + states.shape[3:] != prior.shape
        or states.shape[2] != trace.K + 1
    ):
        raise ValueError("Unexpected sample layout")
    for i in range(0, len(states), 24):
        if not np.array_equal(
            states[i : i + 24, :, -1], prior[i : i + 24].astype("<f2")
        ):
            raise ValueError("Endpoint mismatch")


def fingerprint(a):
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


def fit_one(lib, all_weights, small, states, keep):
    import numpy as np

    if any(t.tensor_type.name != "Q4_K" for t in (all_weights, small)):
        raise ValueError("Unexpected projection format")
    if not np.array_equal(
        g.select(all_weights.data, "attn_output", keep).ravel(), small.data.ravel()
    ):
        raise ValueError("Changed correspondence")
    full = lib.dequantize(all_weights.data.reshape(g.W, -1), all_weights.tensor_type)
    old = lib.dequantize(small.data.reshape(g.W, -1), small.tensor_type)
    omitted = [i for i in range(g.G) if i not in keep]
    x = states.astype("f4").reshape(-1, g.G, g.Q)
    a = np.ascontiguousarray(x[:, keep]).reshape(-1, M)
    b = np.ascontiguousarray(x[:, omitted]).reshape(-1, M)
    missing = np.ascontiguousarray(full.reshape(g.W, g.G, g.Q)[:, omitted]).reshape(
        g.W, M
    )
    y = b @ missing.T
    full_target = (a @ old.T + y).reshape(g.tr.N, trace.K + 1, g.W)
    a = a.reshape(g.tr.N, trace.K + 1, M)
    y = y.reshape(g.tr.N, trace.K + 1, g.W)
    train, *held = split()
    measured = {BASE: errors(a, full_target, held, old)}
    payload = {}
    for arm in CUTS:
        delta = correction(rows(a, train, arm), rows(y, train, arm))
        saved = quant.pack(np.ascontiguousarray(old + delta), kind=12)
        realized = lib.dequantize(saved, small.tensor_type)
        if saved.nbytes != small.n_bytes or np.array_equal(old, realized):
            raise ValueError("Missing quantized edit")
        measured[arm] = errors(a, full_target, held, realized)
        payload[arm] = saved
    return payload, measured


def path(arm):
    if arm not in CUTS:
        raise ValueError("Unknown fit")
    return ROOT / (arm + ".gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "capture": read(trace.READY)["digest"],
        "cut": read(g.READY)["digest"],
        "base": g.deployment(g.SELECTED)[1],
        "writer": checksum(Path(quant.__file__)),
        "lib": checksum(quant.o.LIB),
        "ridge": RIDGE,
    }


def checked(file=READY, verify=False):
    doc = g.tr.j.c.load(file, config())
    _, ref, files, _ = g.deployment(g.SELECTED)
    if (
        set(doc["files"]) != set(CUTS)
        or len(doc["errors"]) != g.D
        or len({v["model"] for v in doc["files"].values()} | {ref["model"]}) != 3
    ):
        raise ValueError("Incomplete fits")
    for k, r in doc["files"].items():
        if (
            r != {**ref, "model": r["model"]}
            or path(k).stat().st_size != files[0].stat().st_size
        ):
            raise ValueError("Deployment changed size")
        if verify:
            g.tr.t.c.tr.r.t.a.verify(r, (path(k), files[1]))
    for row in doc["errors"]:
        if set(row) != set(ORDER[:-1]) or any(
            len(a) != len(METRICS) or any(not math.isfinite(v) or v < 0 for v in a)
            for a in row.values()
        ):
            raise ValueError("Invalid reconstruction")
    return doc


def deployment(arm):
    n, ref, files, vector = g.deployment(g.SELECTED)
    if arm in (BASE, RESET):
        return n, ref, files, vector
    return n, checked()["files"][arm], (path(arm), files[1]), vector


def verify_reload(lib, reader, arm, expected):
    temp = path(arm).with_suffix(".partial")
    saved = lib.GGUFReader(str(temp))
    g.architecture(saved, g.G // 2)
    off = reader.data_offset
    if (
        saved.data_offset != off
        or bytes(saved.data[:off]) != bytes(reader.data[:off])
        or reader.data.nbytes != temp.stat().st_size
        or set(expected) != set(OUTPUTS)
    ):
        raise ValueError("Changed GGUF header or length")
    for a, b in zip(reader.tensors, saved.tensors, strict=True):
        want = expected[a.name] if a.name in expected else fingerprint(a.data)
        if (
            a.name != b.name
            or a.data_offset != b.data_offset
            or a.n_bytes != b.n_bytes
            or fingerprint(b.data) != want
        ):
            raise ValueError("Unverified physical weight")
    temp.replace(path(arm))
    return checksum(path(arm))


def run():
    import numpy as np

    if READY.exists():
        return checked(verify=True)
    cfg = config()
    _, parent, files, _ = g.before()
    _, ref, small, _ = g.deployment(g.SELECTED)
    verify = g.tr.t.c.tr.r.t.a.verify
    verify(parent, files)
    verify(ref, small)
    tr = g.tr
    plan = g.plan_for(g.checked()["rows"], g.SELECTED)
    states = np.memmap(
        trace.checked(), mode="r", dtype="<f2", shape=(tr.N, g.D, trace.K + 1, tr.WIDTH)
    )
    old = np.memmap(tr.checked(), mode="r", dtype="<f4", shape=(tr.N, g.D, tr.WIDTH))
    check_endpoints(states, old)
    print("Confirmed all endpoint coordinates", old.size, flush=True)
    lib = g.bit_tensors.library()
    full = lib.GGUFReader(str(files[0]))
    cut = lib.GGUFReader(str(small[0]))
    tensors = {t.name: t for t in full.tensors}
    smaller = {t.name: t for t in cut.tensors}
    scores = []
    edits = {k: {} for k in CUTS}
    with ExitStack() as stack:
        streams = {}
        for k in CUTS:
            tmp = path(k).with_suffix(".partial")
            shutil.copyfile(small[0], tmp)
            streams[k] = stack.enter_context(tmp.open("r+b"))
        for i, key in enumerate(OUTPUTS):
            t = smaller[key]
            data, stats = fit_one(lib, tensors[key], t, states[:, i], plan[i])
            for k in CUTS:
                streams[k].seek(t.data_offset)
                if streams[k].write(memoryview(data[k]).cast("B")) != t.n_bytes:
                    raise ValueError("Truncated projection")
                edits[k][key] = fingerprint(data[k])
            scores.append(stats)
            print(
                "Checked projection",
                i,
                *(round(stats[k][1], 4) for k in ORDER[:-1]),
                flush=True,
            )
    models = {k: {**ref, "model": verify_reload(lib, cut, k, edits[k])} for k in CUTS}
    verify(parent, files)
    verify(ref, small)
    g.tr.j.c.save(
        READY, cfg, {"files": models, "errors": scores}, lambda f: checked(f, True)
    )
    print("Reloaded equal-size refits", len(models), flush=True)


def job():
    from campaign import Work

    return Work(
        "group-refold-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--refold"),
        (trace.READY, g.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
