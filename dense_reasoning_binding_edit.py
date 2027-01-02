"""Install paired Q4_K neurons and Q6_K output columns in a reversible GGUF."""

import math
import sys
import zlib
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_reasoning_binding_fit as f
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

k, t, d, capture = f.k, f.t, f.d, f.capture
m, b, e, g, p = k.m, k.b, k.e, k.g, k.p
PARENT, MAIN, ARMS = k.PARENT, k.MAIN, f.ARMS
SCRIPT = Path(__file__)
ROOT = capture.ROOT / "install"
DONE = ROOT / "packed.json"
NAMES = ("down", "gate", "up")


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown gated edit")
    return ROOT / (arm + ".z")


@cache
def config():
    capture.checked()
    return {
        "scripts": [
            checksum(file)
            for file in (
                SCRIPT,
                f.SCRIPT,
                k.SCRIPT,
                k.f.SCRIPT,
                p.LIB,
                g.SCRIPT,
                t.fresh.SCRIPT,
            )
        ],
        "input": read(capture.DONE)["digest"],
        "parent": g.model_id(PARENT),
        "arms": list(ARMS),
        "ridge": d.RIDGE,
        "gain": f.FACTOR,
        "margin": f.MARGIN,
        "guard": f.COST,
        "count": f.COUNT,
    }


def checked(file=None):
    doc = b.ref.STORE.load(file or DONE, config())
    if (
        set(doc) != {"source", "blocks", "edits", "channels", "holdouts", "quiet"}
        or doc["source"] != m.checked()["source"]
        or len(doc["channels"]) != f.COUNT
        or sorted(set(doc["channels"])) != doc["channels"]
        or not 0 <= min(doc["channels"]) <= max(doc["channels"]) < f.H
        or not 0 <= doc["quiet"] < 100
        or set(doc["edits"]) != set(ARMS)
        or set(doc["holdouts"]) != {"position", "order", "direct", "product"}
        or [n for _, n, _ in doc["blocks"]] != [k.N, *[f.Q4 * f.H * f.W // 256] * 2]
        or doc["blocks"][0] != [m.checked()["offset"], k.N, doc["source"]]
    ):
        raise ValueError("Unknown gate edit")
    for arm, record in doc["edits"].items():
        if (
            set(record) != {"patch", "tensor", "after", "norm", "exits", "drift"}
            or record["patch"] != checksum(path(arm))
            or len(record["after"]) != 3
            or record["tensor"] != record["after"][0]
            or any(len(v) != 64 for v in record["after"])
            or (record["after"][1:] == [h for _, _, h in doc["blocks"][1:]])
            != (arm == f.MUTE)
            or len(record["drift"]) != 2
            or not all(
                0 <= v < 1000 and math.isfinite(v)
                for v in (record["norm"], *record["drift"])
            )
        ):
            raise ValueError("Packed gate mismatch")
    for row in [
        *doc["holdouts"].values(),
        *(r["exits"] for r in doc["edits"].values()),
    ]:
        if (
            len(row) != 6
            or not 0 <= row[0] <= t.EXIT
            or not 0 <= row[-1] <= min(row[1:5])
            or max(row[1:5]) > 24
            or sum(row[1:5]) * 4 > row[0]
        ):
            raise ValueError("Impossible exit totals")
    return doc


def swap(file, arm, undo):
    """The same XOR patch goes back on the private file before it is deleted."""
    doc = runtime().verified()
    record = doc["edits"][arm]
    patch = zlib.decompress(path(arm).read_bytes())
    pos = 0
    with file.open("r+b") as handle:
        for (offset, n, origin), after in zip(
            doc["blocks"], record["after"], strict=True
        ):
            handle.seek(offset)
            raw = handle.read(n)
            src, dst = (after, origin) if undo else (origin, after)
            if p.digest(raw) != src:
                raise ValueError("Unexpected tensor before gated edit")
            new = (
                int.from_bytes(raw, "little")
                ^ int.from_bytes(patch[pos : pos + n], "little")
            ).to_bytes(n, "little")
            if p.digest(new) != dst:
                raise ValueError("Unexpected tensor after gated edit")
            handle.seek(offset)
            if handle.write(new) != n:
                raise ValueError("Short edit")
            pos += n
    if pos != len(patch):
        raise ValueError("Wrong patch length")


def load():
    import gguf

    reader = gguf.GGUFReader(str(e.s.model(MAIN)))
    tensors = {item.name: item for item in reader.tensors}
    ordered = [tensors[f"blk.25.ffn_{name}.weight"] for name in NAMES]
    source = []
    blocks = []
    for name, item in zip(NAMES, ordered, strict=True):
        down = name == "down"
        dims = (f.W, f.H) if down else (f.H, f.W)
        size = p.q6.SIZE if down else f.Q4
        if (
            list(item.shape[:2]) != list(reversed(dims))
            or item.n_elements != f.W * f.H
            or item.tensor_type.name != ("Q6_K" if down else "Q4_K")
        ):
            raise ValueError("Unexpected gated projections")
        payload = item.data.reshape(dims[0], dims[1] // 256, size)
        source.append(payload)
        blocks.append([int(item.data_offset), int(payload.nbytes), p.digest(payload)])
    raw = p.patch(source[0].tobytes(), m.path(PARENT).read_bytes())
    if p.digest(raw) != m.checked()["edits"][PARENT]["tensor"]:
        raise ValueError("Wrong parent down projection")
    import numpy as np

    parent = np.frombuffer(raw, dtype=np.uint8).reshape(source[0].shape)
    return source, blocks, parent


def store(arm, source, changed):
    import numpy as np

    delta = b"".join((a ^ v).tobytes() for a, v in zip(source, changed, strict=True))
    binary = zlib.compress(delta, 2)
    pos = 0
    for a, v in zip(source, changed, strict=True):
        n = a.nbytes
        view = np.frombuffer(delta, dtype=np.uint8, count=n, offset=pos).reshape(
            a.shape
        )
        if not np.array_equal(view ^ v, a):
            raise ValueError("Patch does not restore source")
        pos += n
    tmp = path(arm).with_suffix(".partial")
    tmp.write_bytes(binary)
    tmp.replace(path(arm))
    after = [p.digest(v) for v in changed]
    return {"patch": p.digest(binary), "tensor": after[0], "after": after}


def fit():
    import numpy as np

    if DONE.exists():
        return checked()
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    x, feature, rms, gap = f.inputs()
    channels = f.select(feature)
    holds = f.holdouts(x[: t.EXIT])
    weights = f.fit(x, gap)
    _, targets = d.labels(d.inventory())
    _, _, basis, *_ = m.d.readout()
    vocab = d.c.config()["vocab"]
    idx = np.array([vocab.index(token) for _, token in t.requests()[:2]])
    dual = np.linalg.solve(basis @ basis.T, basis)[idx]
    source, blocks, parent = load()
    out = {
        "source": blocks[0][2],
        "blocks": blocks,
        "edits": {},
        "channels": channels.tolist(),
        "holdouts": holds,
        "quiet": float(np.abs(feature[:, channels]).max()),
    }
    codes, scales = p.q6.extract(parent)
    step = scales[:, channels // 16]
    active = f.outputs(step, basis, dual, idx, np.median(rms))
    before = codes[:, channels] * step
    prior = feature[:, channels] @ (before.T @ basis[idx].T)
    mask = np.ones(f.H, dtype=bool)
    mask[channels] = False
    for arm in ARMS:
        changed = [None, source[1].copy(), source[2].copy()]
        new = codes.copy()
        if arm == f.MUTE:
            new[:, channels] = 0
            states = feature[:, channels]
        else:
            gate, up = f.materialize(*f.terms(weights, arm))
            changed[1][channels], changed[2][channels] = gate, up
            new[:, channels] = active
            states = f.activation(x, changed[1][channels], changed[2][channels])
        if any(
            not np.array_equal(a[mask], b[mask])
            for a, b in zip(source[1:], changed[1:], strict=True)
        ):
            raise ValueError("Unrelated gate changed")
        changed[0] = p.q6.replace(parent, new)
        restored, steps = p.q6.extract(changed[0])
        if (
            not np.array_equal(restored, new)
            or not np.array_equal(steps, scales)
            or not np.array_equal(restored[:, mask], codes[:, mask])
        ):
            raise ValueError("Effect outside selected columns")
        after = restored[:, channels] * step
        shift = states @ (after.T @ basis[idx].T) - prior
        z = gap + (shift[: t.EXIT, 0] - shift[: t.EXIT, 1]) / rms[: t.EXIT]
        guard = shift[t.EXIT :]
        rec = {
            **store(arm, source, changed),
            "exits": d.score(z, targets[:, 0]),
            "norm": float(np.linalg.norm(after - before)),
            "drift": [float(np.mean(guard**2) ** 0.5), float(np.max(np.abs(guard)))],
        }
        out["edits"][arm] = rec
        print(arm, rec["exits"], rec["drift"], flush=True)
    b.ref.STORE.save(DONE, cfg, out, checked)
    return checked()


@cache
def runtime():
    unit = isolated(e)
    unit.ROOT = ROOT / "general"
    unit.ARMS, unit.pack, unit.swap = ARMS, sys.modules[__name__], swap
    return unit


@cache
def gameplay(fresh=False):
    parent = t.fresh.game() if fresh else g
    if fresh:
        stage = isolated(t.fresh)
        stage.ROOT = ROOT / "unfamiliar"
        stage.ARMS = ARMS
        stage.r = SimpleNamespace(m=m, t=k.base.t, MAIN=MAIN, DONE=DONE)
        stage.runtime = lambda key: runtime()
        unit = stage.game()
    else:
        unit = isolated(g)
        unit.ROOT = ROOT / "familiar"
        unit.ARMS = ARMS
        unit.m = SimpleNamespace(r=m.r, runtime=runtime, DONE=DONE, MAIN=MAIN)
    local = unit.checked
    unit.checked = lambda key, file=None: (
        parent.checked(key, file) if key == g.BASE else local(key, file)
    )
    return unit


def jobs():
    stage = isolated(k)
    stage.ARMS, stage.DONE, stage.SCRIPT = ARMS, DONE, SCRIPT
    stage.runtime, stage.gameplay = runtime, gameplay
    for task in stage.jobs():
        task = replace(
            task, key=task.key.replace("reasoning-protect-", "reasoning-binding-")
        )
        if task.marker == DONE:
            task = replace(
                task, command=("bash", "run-reasoning-gates"), requires=(capture.DONE,)
            )
        yield task


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            fit()
        else:
            _, name, mode = sys.argv
            if mode in ("game", "fresh"):
                gameplay(mode == "fresh").run(name)
            else:
                runtime().run(name, mode)
            print("Verified gated deployment", name, mode)
