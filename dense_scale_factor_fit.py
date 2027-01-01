"""Export signed interaction predictors and a matched zero adapter on Joint 2.63B."""

import math
import sys
from pathlib import Path

import dense_scale_factor_solver as s
from binding_portable import checksum
from width_study import read

h, p, a, b = s.h, s.p, s.a, s.split.b
tr = p.tr
c, j, f = tr.c, tr.j, tr.f
SCRIPT = Path(__file__)
SOURCE = "joint7"
ROOT = tr.ROOT / "single"
READY = ROOT / "files.json"
HELD = ROOT / "evaluation.json"
ZERO = "zero"
PLAN = {
    ZERO: (s.COPY, 0),
    s.COPY: (s.COPY, 1),
    "negcopy": (s.COPY, -1),
    s.GAIN: (s.GAIN, 1),
    "neggain": (s.GAIN, -1),
}
ARMS = tuple(PLAN)
EXPAND = j.d.previous.isolate(b)
EXPAND.RANK = s.RANK


def extra():
    return s.RANK * (h.width(SOURCE) + tr.f.W)


def files(m):
    if m not in ARMS:
        raise ValueError("Unknown edit")
    return tr.deployment(SOURCE)[2][0], ROOT / (m + ".lora.gguf")


def config():
    return {
        "script": checksum(SCRIPT),
        "features": read(h.stage().marker(SOURCE))["digest"],
        "source": tr.deployment(SOURCE)[1],
        "solver": checksum(s.SCRIPT),
        "relative": checksum(s.split.SCRIPT),
        "ridge": checksum(b.SCRIPT),
        "reference": read(tr.stage().marker(a.REF))["digest"],
        "order": checksum(p.SCRIPT),
        "writer": checksum(Path(b.a.__file__)),
    }


def measured(name):
    import numpy as np

    z = h.stage()
    w = h.width(SOURCE)
    start = p.offset(name)
    qs = tr.questions(name)
    idx = np.array(p.groups(qs))
    subset = slice(start, start + len(qs))
    traces = np.memmap(
        z.marker(SOURCE).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(tr.TOTAL + len(h.DUP), z.stride(SOURCE) // 4),
    )[: tr.TOTAL]

    def inputs(section):
        return traces[section, : 4 * w].reshape(-1, 4, w).astype(float)

    current = traces[subset, 4 * w : 4 * w + f.W].astype(float)
    padded = np.memmap(
        p.trace(a.REF),
        dtype="<f4",
        mode="r",
        shape=(tr.TOTAL + len(h.DUP), c.trace.stride(c.W) // 4),
    )
    goal = padded[subset, p.SITE * f.W : (p.SITE + 1) * f.W].astype(float)
    return (
        inputs(subset),
        inputs(slice(-384, None)) if name == "train" else None,
        current,
        goal,
        idx,
    )


def weights(saved):
    import numpy as np

    left = saved[b.A][4:].astype(float).T * b.a.ALPHA / (4 + s.RANK)
    right = saved[b.B][:, 4:].astype(float).T
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Nonfinite edit")
    return left, right


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    ref = tr.deployment(SOURCE)[1]
    if set(doc["refs"]) != set(ARMS) or len(
        {v["adapter"] for v in doc["refs"].values()}
    ) != len(ARMS):
        raise ValueError("Missing or repeated writes")
    if set(doc["train"]) != set(ARMS) or set(doc["guard"]) != set(s.TASKS):
        raise ValueError("Missing diagnostics")
    for k, v in doc["refs"].items():
        if (
            v["model"] != ref["model"]
            or v["parameters"] != ref["parameters"] + extra()
            or v["bytes"] != ref["bytes"] + 2 * extra()
            or v["bytes"] != sum(q.stat().st_size for q in files(k))
        ):
            raise ValueError("Changed deployment budget")
        if verify:
            tr.r.t.a.verify(v, files(k))
    validate(doc["train"])
    for pair in doc["guard"].values():
        if (
            len(pair) != 2
            or any(
                len(line) != 5 or not all(math.isfinite(v) and v >= 0 for v in line)
                for line in pair
            )
            or max(pair[0]) > 1.0e-10
        ):
            raise ValueError("Invalid training constraint")
    return doc


def deployment(m):
    if m in (c.BASE, c.RESET):
        return tr.t.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def validate(metrics):
    if set(metrics) != set(ARMS) or metrics[ZERO] != [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]:
        raise ValueError("Failed zero check")
    for task in s.TASKS:
        v, opp = metrics[task], metrics["neg" + task]
        if (
            len(v) != 6
            or not all(math.isfinite(x) and x >= 0 for x in v + opp)
            or v[1:] != opp[1:]
            or not math.isclose(v[0] + opp[0], 2 + 2 * v[1], rel_tol=1.0e-10)
        ):
            raise ValueError("Asymmetric negative control")


def provenance():
    h.stage().checked(SOURCE, verify=True)
    tr.stage().checked(a.REF, verify=True)
    _, ref, paths = tr.deployment(SOURCE)
    tr.r.t.a.verify(ref, paths)
    return ref, paths


def fit():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    ref, paths = provenance()
    x, guard, u, v, idx = measured("train")
    if (len(x), len(idx), len(guard)) != (288, 72, 384):
        raise ValueError("Unexpected training split")
    trained = s.learn(x, guard, u, v, idx)
    gg = bit_tensors.library()
    reader = gg.GGUFReader(str(paths[1]))
    if reader.fields["adapter.lora.alpha"].contents() != b.a.ALPHA:
        raise ValueError("Changed source gain")
    base = {t.name: t.data for t in reader.tensors}
    refs, train, protect = {}, {}, {}
    for m, (task, sign) in PLAN.items():
        left, right = trained[task]
        mats = EXPAND.expand(base, left * sign, right)
        path = files(m)[1]
        b.a.write(gg, path, mats)
        out = gg.GGUFReader(str(path))
        saved = {t.name: t.data for t in out.tensors}
        if (
            sum(t.size for t in saved.values()) - sum(t.size for t in base.values())
            != extra()
        ):
            raise ValueError("Wrong number of stored elements")
        pair = weights(saved)
        if sign == 1:
            protect[m] = [s.protected(x, guard, idx, w) for w in (trained[task], pair)]
        if not np.array_equal(saved[b.A][:4], base[b.A]) or not np.array_equal(
            saved[b.B][:, :4].astype(float) / 4, base[b.B]
        ):
            raise ValueError("Changed previous contribution")
        train[m] = s.audit(x, idx, u, v, pair, task)
        refs[m] = {
            **ref,
            "adapter": checksum(path),
            "parameters": ref["parameters"] + extra(),
            "bytes": sum(k.stat().st_size for k in files(m)),
        }
        print("Verified signed edit", m, refs[m]["bytes"], train[m], flush=True)
    tr.r.t.a.verify(ref, paths)
    j.c.save(
        READY,
        cfg,
        {"refs": refs, "train": train, "guard": protect},
        lambda path: checked(path, True),
    )


def held_config():
    return {
        "script": checksum(SCRIPT),
        "stored": read(READY)["digest"],
        "solver": checksum(s.SCRIPT),
    }


def tested(path=HELD):
    data = j.c.load(path, held_config())
    if set(data) != set(p.PANELS):
        raise ValueError("Missing transfer panel")
    for panel in data.values():
        validate(panel)
    return data


def test():
    import bit_tensors

    if HELD.exists():
        return tested()
    checked(verify=True)
    provenance()
    gg = bit_tensors.library()
    doc = {}
    for name in p.PANELS:
        x, guard, u, v, idx = measured(name)
        if guard is not None or len(x) != 384 or len(idx) != 96:
            raise ValueError("Unexpected test split")
        metrics = {}
        for m, (task, _) in PLAN.items():
            reader = gg.GGUFReader(str(files(m)[1]))
            pair = weights({t.name: t.data for t in reader.tensors})
            metrics[m] = s.audit(x, idx, u, v, pair, task)
            print("Held", name, m, metrics[m], flush=True)
        doc[name] = metrics
    j.c.save(HELD, held_config(), doc, tested)


def jobs():
    from campaign import Work

    args = ("flock", ".local/budget-gram.lock", "./run-block-cut", "--factor-fit")
    yield Work("factor-edit-fit", READY, (*args, "fit"), (h.stage().marker(SOURCE),))
    yield Work("factor-edit-local", HELD, (*args, "held"), (READY,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"fit": fit, "held": test}[sys.argv[1]]()
