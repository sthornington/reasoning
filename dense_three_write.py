"""Install a four-channel calculation at layer 13 of the 2.28B Joint14 export."""

import math
from pathlib import Path

import dense_switch_pair as pair
import dense_switch_quiet as quiet
import dense_three_replication as r
from binding_portable import checksum
from width_study import read

m, tr, j = r.m, r.tr, r.j
SCRIPT = Path(__file__)
ROOT = r.ROOT / "channels"
READY = ROOT / "fit.json"
ORIGINAL, RESET = "original", "restore"
PAD, MUTE, TWO, THREE, RECODE, REVERSE = (
    "pad",
    "mute",
    "two",
    "three",
    "recoded",
    "reverse",
)
ARMS = PAD, MUTE, TWO, THREE, RECODE, REVERSE
ORDER = (ORIGINAL, *ARMS, RESET)
W = 2816
H = 5120
BASE = "blk.13.ffn_"
G, U, D, N = (BASE + x + ".weight" for x in ("gate", "up", "down", "norm"))
A, B = pair.A, pair.B


def base():
    return tr.deployment(m.MODEL)


def files(name):
    if name not in ORDER:
        raise ValueError("Unregistered intervention")
    paths = base()[2]
    return (
        paths if name in (ORIGINAL, RESET) else (paths[0], ROOT / (name + ".lora.gguf"))
    )


def config():
    return {
        "driver": checksum(SCRIPT),
        "model": base()[1],
        "writer": checksum(Path(pair.__file__)),
        "reader": checksum(Path(m.__file__)),
        "constraints": checksum(Path(quiet.__file__)),
        "capture": read(tr.stage().marker(m.MODEL))["digest"],
        "teacher": read(m.product.f.teacher.marker(tr.s.TRAIN))["digest"],
        "implementation": [
            checksum(Path(t.__file__)) for t in (m.product, m.reader, m.capture)
        ],
    }


def padded(old):
    import numpy as np

    new = dict(old)
    for name in (pair.GATE, pair.UP):
        if np.any(new.pop(name + B)) or new.pop(name + A).shape != (2, W):
            raise ValueError("Previous gate not empty")
    if old[D + A].shape != (4, H) or old[D + B].shape != (W, 4):
        raise ValueError("Expected rank four")
    if np.any(old[pair.DOWN + A][4:]) or np.any(old[pair.DOWN + B][:, 4:]):
        raise ValueError("Existing site active")
    new[pair.DOWN + A] = old[pair.DOWN + A][:4].copy()
    new[pair.DOWN + B] = old[pair.DOWN + B][:, :4] / 2
    new[D + A] = np.pad(old[D + A], ((0, 4), (0, 0)))
    new[D + B] = np.pad(2 * old[D + B], ((0, 0), (0, 4)))
    for k in (pair.DOWN, D):
        prev = old[k + B]
        curr = new[k + B]
        if not np.array_equal(
            prev[:, :4].astype(float) / prev.shape[1],
            curr[:, :4].astype(float) / curr.shape[1],
        ):
            raise ValueError("Rounding changed an inherited output")
    for k in (G, U):
        new[k + A] = np.zeros((4, W), dtype="<f2")
        new[k + B] = np.zeros((H, 4), dtype="<f2")
    if sum(x.size for x in new.values()) - sum(x.size for x in old.values()) != 5120:
        raise ValueError("Changed layout size")
    return new


def factors(name, weights):
    import numpy as np

    if name == TWO:
        gate = weights[:, 2]
        return (
            np.stack((gate, -gate, gate, -gate)),
            weights[:, 1],
            np.array([0.5, -0.5, 0.5, -0.5]),
        )
    premise, rule, code = weights[:, [5, 6, 4] if name == RECODE else [1, 3, 4]].T
    plus, minus = rule + code, rule - code
    return (
        np.stack((plus, -plus, minus, -minus)),
        premise,
        np.array([1.0, 1.0, -1.0, -1.0]),
    )


def activate(x, g, u):
    import numpy as np

    v = x @ g.T
    return (v * np.exp(-np.logaddexp(0.0, -v))) * (x @ u.T)


def material(gg, model, old, states):
    import numpy as np

    ts = {x.name: x for x in gg.GGUFReader(str(model)).tensors}

    def values(k, n, which):
        t = ts[k]
        data = t.data.reshape(n, -1)[which]
        return gg.quants.dequantize(data, t.tensor_type).astype(float)

    scale = np.sqrt(W) * ts[N].data.reshape(-1).astype(float)
    g, u = [values(k, H, slice(None)) for k in (G, U)]
    d = values(D, W, slice(None)) + 0.5 * old[D + B].astype(float) @ old[D + A].astype(
        float
    )
    if (
        g.shape != (H, W)
        or u.shape != (H, W)
        or d.shape != (W, H)
        or not np.all(np.abs(scale) > 0)
    ):
        raise ValueError("Layer dimensions changed")
    # Rank by RMS size of the channel's original residual write, using only training and guard rows.
    z = activate(states * scale, g, u)
    energy = np.mean(z**2, axis=0) * np.sum(d**2, axis=0)
    pick = np.sort(np.argsort(energy, kind="stable")[:4])
    heads = values("token_embd.weight", 131072, list(pair.p.f.TOKENS))
    gain = ts["output_norm.weight"].data.reshape(-1).astype(float)
    if tuple(pair.p.f.TOKENS) != (57445, 14089, 1349, 1398) or "output.weight" in ts:
        raise ValueError("Unexpected token codes")
    return pick, (g[pick], u[pick], d[:, pick]), scale, heads, gain


def install(name, layout, idx, original, scale, weights, value):
    import numpy as np

    new = {k: v.copy() for k, v in layout.items()}
    if name == PAD:
        return new
    g, u, down = original
    gates, up, signs = factors(name, weights)
    for k, want, was in [(G, gates, g), (U, np.tile(up, (4, 1)), u)]:
        new[k + A][:] = 2 * (want / scale - was)
        new[k + B][idx] = np.eye(4)
    gain = 0.0 if name == MUTE else -1.0 if name == REVERSE else 1.0
    new[D + A][4:, idx] = np.eye(4)
    new[D + B][:, 4:] = 4 * (gain * np.outer(value, signs) - down)
    if any(x.dtype != "<f2" or not np.isfinite(x).all() for x in new.values()):
        raise ValueError("Invalid stored factors")
    return new


def metric(saved, idx, data, scale, states, signals, value):
    import numpy as np

    g, u, d = data

    def effective(k, raw):
        return raw + 0.5 * saved[k + B][idx].astype(float) @ saved[k + A].astype(float)

    hidden = activate(states * scale, effective(G, g), effective(U, u))
    down = d + 0.25 * saved[D + B][:, 4:].astype(float) @ saved[D + A][4:, idx].astype(
        float
    )
    actual = hidden @ down.T
    ideal = np.outer(signals, value)
    error = np.linalg.norm(actual[:288] - ideal) / max(np.linalg.norm(ideal), 1.0e-9)
    align = int(np.sum((actual[:288] @ value) * signals > 0))
    ratio = np.sqrt(np.mean(actual[288:] ** 2)) / max(
        np.sqrt(np.mean(ideal**2)), 1.0e-9
    )
    return [float(error), align, float(ratio)]


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    ref = base()[1]
    if (
        set(doc["refs"]) != set(ARMS)
        or len(set(doc["picked"])) != 4
        or any(not 0 <= i < H for i in doc["picked"])
        or len({v["adapter"] for v in doc["refs"].values()}) != len(ARMS)
    ):
        raise ValueError("Incomplete four-channel comparison")
    for name, vals in doc["refs"].items():
        model, path = files(name)
        if (
            vals["parameters"] != ref["parameters"] + 5120
            or vals["model"] != ref["model"]
            or vals["bytes"] != model.stat().st_size + path.stat().st_size
            or not ref["bytes"] < vals["bytes"] < ref["bytes"] + 16000
            or (verify and checksum(path) != vals["adapter"])
        ):
            raise ValueError("Different deployment")
    if len({x["bytes"] for x in doc["refs"].values()}) != 1 or set(
        doc["metrics"]
    ) != set(ARMS) - {PAD, MUTE}:
        raise ValueError("Unequal cost or incomplete diagnostics")
    for error, n, leak in doc["metrics"].values():
        if not (math.isfinite(error) and math.isfinite(leak) and 0 <= n <= 288):
            raise ValueError("Invalid training result")
    return doc


def deployment(name):
    if name in (ORIGINAL, RESET):
        return base()
    return base()[0], checked()["refs"][name], files(name)


def train():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    _, ref, paths = base()
    verify = tr.r.t.a.verify
    verify(ref, paths)
    gg = bit_tensors.library()
    rd = gg.GGUFReader(str(paths[1]))
    if rd.fields["adapter.lora.alpha"].contents() != 2:
        raise ValueError("Unexpected scale")
    old = {x.name: x.data.copy() for x in rd.tensors}
    layout = padded(old)
    state = m.capture.states(m.MODEL)[0]
    x = m.reader.normalize(state[:288, 26])
    guards = m.reader.normalize(state[-384:, 26])
    states = np.vstack((x, guards))
    rms = float(np.median(np.sqrt(np.mean(state[:288, 51].astype(float) ** 2, axis=1))))
    y = m.targets(
        tr.questions("train"), m.product.f.teacher.checked(tr.s.TRAIN)["rows"]
    )
    w = quiet.adjust(x, guards, m.reader.readout(state[:288, 26], y))
    idx, data, scale, heads, gain = material(gg, paths[0], old, states)
    doc = {"picked": idx.tolist(), "refs": {}, "metrics": {}}
    for name in ARMS:
        gates, up, signs = factors(name, w)
        signal = activate(x, gates, np.tile(up, (4, 1))) @ signs
        if name == REVERSE:
            signal = -signal
        magnitude = float(np.median(np.abs(signal)))
        if magnitude < 1e-5 or not np.isfinite(signal).all():
            raise ValueError("Degenerate product")
        value = pair.design(heads, gain, rms, magnitude)
        new = install(name, layout, idx, data, scale, w, value)
        target = files(name)[1]
        pair.write(gg, target, new)
        saved = {x.name: x.data.copy() for x in gg.GGUFReader(str(target)).tensors}
        doc["refs"][name] = {
            **ref,
            "adapter": checksum(target),
            "parameters": ref["parameters"] + 5120,
            "bytes": paths[0].stat().st_size + target.stat().st_size,
        }
        if name not in (PAD, MUTE):
            doc["metrics"][name] = metric(
                saved, idx, data, scale, states, signal, value
            )
            print(
                "Training residual error, signs, guard ratio",
                name,
                doc["metrics"][name],
                flush=True,
            )
    verify(ref, paths)
    j.c.save(READY, cfg, doc, lambda file: checked(file, True))


def job():
    from campaign import Work

    return Work(
        "three-factor-write",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-write"),
        (r.DONE, tr.stage().marker(m.MODEL), m.product.f.teacher.marker(tr.s.TRAIN)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        train()
