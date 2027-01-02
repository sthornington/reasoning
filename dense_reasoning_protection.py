"""Quantize a constrained rank-two edit and score the standalone students."""

import math
import sys
import zlib
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_reasoning_protect_fit as f
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

t, base, m = f.t, f.r, f.m
p, e, b, r, g = base.p, base.e, base.b, base.r, base.g
MAIN, N, digest, patch = m.MAIN, m.N, m.digest, m.patch
SCRIPT = Path(__file__)
ROOT = t.ROOT / "deploy"
DONE = ROOT / "fit.json"
RAW = "unpolished"
ARMS = (f.FIXED, f.SOFT, RAW, f.LOOSE, f.SWAP)
PARENT = base.t.PARENT


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected protection policy")
    return ROOT / (arm + ".xor.z")


@cache
def config():
    t.checked()
    m.checked()
    return {
        "scripts": [checksum(k) for k in (SCRIPT, f.SCRIPT, g.SCRIPT, t.fresh.SCRIPT)],
        "capture": read(t.DONE)["digest"],
        "starting_file": g.model_id(PARENT),
        "arms": list(ARMS),
        "prior": read(m.DONE)["digest"],
        "ridge": f.RIDGE,
        "soft": f.RELAX,
        "margin": f.MARGIN,
        "rounds": f.ROUNDS,
    }


def checked(file=None):
    doc = b.ref.STORE.load(file or DONE, config())
    parent = m.checked()
    if (
        set(doc) != {"source", "offset", "edits", "rank", "reference"}
        or doc["source"] != parent["source"]
        or doc["offset"] != parent["offset"]
        or set(doc["edits"]) != set(ARMS)
        or doc["rank"] != 1392
        or doc["reference"] != [384, 275, 19, 0, 0, 20]
    ):
        raise ValueError("Inconsistent protected rank or reference")
    for name, result in doc["edits"].items():
        if (
            set(result)
            != {
                "patch",
                "tensor",
                "moved",
                "norm",
                "error",
                "projection",
                "before",
                "after",
            }
            or result["patch"] != checksum(path(name))
            or len(result["tensor"]) != 64
            or not 0 < result["moved"] <= r.WIDTH * p.W
            or not 0 < result["norm"] < 100
            or len(result["projection"]) != 4
            or not all(
                0 <= v < 100 and math.isfinite(v)
                for v in [result["error"], *result["projection"]]
            )
            or (name in (f.FIXED, f.SWAP) and result["projection"][1] > 1e-5)
        ):
            raise ValueError("Invalid decoded correction")
        for key in ("before", "after"):
            stats = result[key]
            if (
                len(stats) != 6
                or not 0 <= stats[1] <= stats[0] <= 384
                or any(type(v) != int for v in stats)
                or any(not 0 <= k <= 24 for k in stats[2:])
            ):
                raise ValueError("Invalid fitting totals")
    return doc


def encode(data, old, step, coeff, dual, basis, index, refine):
    import numpy as np

    new = old.copy()
    for start in range(0, r.WIDTH, 1024):
        take = slice(start, start + 1024)
        spacing = np.repeat(step[:, start // 16 : start // 16 + 64], 16, axis=1)
        new[:, take] = f.encode(coeff[take], spacing, old[:, take], basis, dual, index)
        if refine:
            new[:, take] = f.polish(
                new[:, take], spacing, old[:, take], basis[index], coeff[take]
            )
    packed = p.q6.replace(data, new)
    actual, scales = p.q6.extract(packed)
    if not np.array_equal(new, actual) or not np.array_equal(step, scales):
        raise ValueError("Wrong integer codes or changed scales")
    changed = (actual - old) * np.repeat(step, 16, axis=1)
    return packed, changed


def evaluate(arm, source, data, codes, scales, coeff, study):
    import numpy as np

    x, guard, z, other, y, _, dual, basis, index = study
    packed, change = encode(data, codes, scales, coeff, dual, basis, index, arm != RAW)
    binary = zlib.compress((packed ^ source).tobytes(), 2)
    if (
        patch(source.tobytes(), binary) != packed.tobytes()
        or patch(packed.tobytes(), binary) != source.tobytes()
    ):
        raise ValueError("Patch did not restore the stock file")
    tmp = path(arm).with_suffix(".partial")
    tmp.write_bytes(binary)
    tmp.replace(path(arm))
    actual = change.T @ basis[index].T

    def movement(values):
        v = guard @ values
        return [float(np.sqrt(np.mean(v * v))), float(np.abs(v).max())]

    return {
        "patch": digest(binary),
        "tensor": digest(packed),
        "moved": int(np.count_nonzero(change)),
        "norm": float(np.linalg.norm(change)),
        "error": float(np.linalg.norm(coeff - actual) / np.linalg.norm(coeff)),
        "projection": movement(coeff) + movement(actual),
        "before": f.stats(z + x @ coeff, other, y),
        "after": f.stats(z + x @ actual, other, y),
    }


def fit():
    import numpy as np

    if DONE.exists():
        return checked()
    cfg = config()
    ROOT.mkdir(exist_ok=True)
    ref = m.checked()
    source = p.read_tensor(MAIN)
    if digest(source.data) != ref["source"] or source.data_offset != ref["offset"]:
        raise ValueError("Original tensor mismatch")
    stock = source.data.reshape(p.W, -1, p.q6.SIZE)
    raw = patch(stock.tobytes(), m.path(PARENT).read_bytes())
    if digest(raw) != ref["edits"][PARENT]["tensor"]:
        raise ValueError("Incorrect parent transfer")
    data = np.frombuffer(raw, dtype=np.uint8).reshape(stock.shape)
    codes, step = p.q6.extract(data)
    study = f.inputs()
    x, guard, z, other, y, sel, *_ = study
    if len(guard) != 1392 or sel.sum() != 192:
        raise ValueError("Missing protected or target histories")
    proposals, rank = f.proposals(x[sel], guard, z[sel], other[sel], y[sel])
    out = {
        "source": ref["source"],
        "offset": ref["offset"],
        "edits": {},
        "rank": rank,
        "reference": f.stats(z, other, y),
    }
    proposals[RAW] = proposals[f.FIXED]
    for arm in ARMS:
        coeff = proposals[arm]
        item = evaluate(arm, stock, data, codes, step, coeff, study)
        out["edits"][arm] = item
        print(
            arm,
            item["before"],
            item["after"],
            item["projection"],
            item["norm"],
            flush=True,
        )
    b.ref.STORE.save(DONE, cfg, out, checked)
    return checked()


@cache
def runtime():
    unit = isolated(e)
    unit.ROOT = ROOT / "general"
    unit.ARMS = ARMS
    unit.pack = sys.modules[__name__]
    return unit


@cache
def gameplay(fresh=False):
    # Retain both existing game protocols and compare against their own controls.
    parent = t.fresh.game() if fresh else g
    if fresh:
        stage = isolated(t.fresh)
        stage.ROOT = ROOT / "unfamiliar"
        stage.ARMS = ARMS
        stage.r = SimpleNamespace(m=m, t=base.t, MAIN=MAIN, DONE=DONE)
        stage.runtime = lambda key: runtime()
        unit = stage.game()
    else:
        unit = isolated(g)
        unit.ROOT = ROOT / "familiar"
        unit.ARMS = ARMS
        unit.m = sys.modules[__name__]
    local = unit.checked
    unit.checked = lambda k, file=None: (
        parent.checked(k, file) if k == g.BASE else local(k, file)
    )
    return unit


def jobs():
    from campaign import Work

    yield Work(
        "reasoning-protect-fit", DONE, ("bash", "run-reasoning-protect"), (t.DONE,)
    )
    for name in ARMS:
        requires = [DONE]
        for panel in e.test.PANELS:
            marker = runtime().marker(name, panel)
            yield Work(
                f"reasoning-protect-{name}-{panel}",
                marker,
                (
                    "flock",
                    ".local/gpu.lock",
                    "python3",
                    "-Bu",
                    SCRIPT.name,
                    name,
                    panel,
                ),
                (*requires, m.runtime().marker(PARENT, panel)),
            )
            requires.append(marker)
        for fresh, mode in ((False, "game"), (True, "fresh")):
            original = t.fresh.game() if fresh else g
            yield Work(
                f"reasoning-protect-{name}-{mode}",
                gameplay(fresh).marker(name),
                ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, name, mode),
                (*requires, original.marker(g.BASE), original.marker(PARENT)),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            fit()
        else:
            _, arm, mode = sys.argv
            if mode in ("game", "fresh"):
                gameplay(mode == "fresh").run(arm)
            else:
                runtime().run(arm, mode)
            print("Verified protected treatment", arm, mode)
