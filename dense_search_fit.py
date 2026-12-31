"""Add conditional next-action channels to the paired 120B comparison files."""

import math
import sys
from functools import cache
from pathlib import Path

import dense_evidence_capture as capture
import dense_polar_fit as donors
from binding_portable import checksum
from width_study import read

ready, cap, trial = donors.ready, donors.cap, donors.trial
origin = donors.family(donors.LARGE)
FILES, prior, c = ready.FILES, ready.prior, ready.c
cases, TRAIN = ready.cases, capture.cases.HALF
STRUCT, DIRECT, ASK, SWAP, OFF = RULES = (
    "states",
    "classify",
    "ask",
    "exchange",
    "disabled",
)
RESET = ready.RESET
ARMS = (*RULES, RESET)
COUNT = 5
SLOTS = slice(ready.SLOTS.stop, ready.SLOTS.stop + COUNT)
GUARDS = ready.TRAIN + ready.GUARDS - cap.d.GUARD


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown stacked layout")
    return capture.cases.ROOT / "policy" / k / "fit.json"


def model(k):
    return marker(k).parent / "channels.gguf"


def path(k, arm):
    if arm not in RULES:
        raise ValueError("Unknown policy")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    return {
        "study": checksum(Path(__file__)),
        "parent": origin.config(k),
        "answers": read(origin.marker(k))["digest"],
        "capture": checksum(Path(capture.__file__)),
        "evidence": read(capture.capture(k).stage(k).marker(k))["digest"],
        "data": read(capture.cases.READY)["digest"],
    }


@cache
def writer():
    library = cap.parent.isolated(ready)
    library.N = COUNT
    return library


def targets(n):
    import numpy as np

    i = np.arange(n) % 8
    card = np.array(capture.cases.CARD, dtype=float)[i] * 2 - 1
    measurement = np.array(capture.cases.OBS, dtype=float)[i] * 2 - 1
    one = np.ones(n)
    web = np.where((card > 0) & (measurement < 0), 1.0, -1.0)
    submit = np.where((card > 0) & (measurement > 0), 1.0, -1.0)
    return np.column_stack((card, measurement, one, web, submit))


def gates(weights):
    import numpy as np

    quiet, card, measurement, one, web, submit = weights
    return quiet + 6 * np.stack(
        (-card, card - measurement - one, card + measurement - one, web, submit)
    )


def train(x, n):
    import numpy as np

    if n % 8 or not 0 < n < len(x):
        raise ValueError("Missing contexts")
    goals = np.zeros((len(x), 6))
    goals[n:, 0] = -18.0
    goals[:n, 1:] = targets(n)
    w = ready.ridge(x, goals)
    return gates(w), np.repeat(w[3:4] / 8, COUNT, axis=0)


def routes(arm):
    import numpy as np

    if arm not in RULES:
        raise ValueError("Unexpected readout")
    z = np.zeros((4, COUNT))
    if arm == OFF:
        return z
    web, submit = (3, 4) if arm == DIRECT else (1, 2)
    first, second = (3, 2) if arm == SWAP else (2, 3)
    z[first, 0] = 1
    z[second, web] = 1
    if arm != ASK:
        z[:2, submit] = 1
    return z


def deficit(records):
    import numpy as np

    gaps = []
    for i, r in enumerate(records):
        yes, no = r[8:10]
        fact, web = r[12:14]
        goal = fact if i % 8 < 2 else web if i % 8 in (2, 4) else max(yes, no)
        if not math.isfinite(goal) or r[6] + 1e-5 < goal:
            raise ValueError("Unmatched action logit")
        gaps.append(r[6] - goal)
    value = 3 + float(np.quantile(gaps, 0.95))
    if not 0 < value < 100:
        raise ValueError("Unusable calibration")
    return value


def choose(z, down, protected):
    import numpy as np

    energy = (z * z).mean(axis=0) * (down * down).sum(axis=0)
    if len(protected) != ready.N or not np.isfinite(energy).all():
        raise ValueError("Missing earlier edit")
    used = {j // 256 for j in protected}
    selected = []
    for index in np.argsort(energy, kind="stable"):
        if index // 256 not in used:
            used.add(index // 256)
            selected.append(int(index))
            if len(selected) == COUNT:
                return selected
    raise ValueError("Insufficient unused blocks")


def measurements(k, width):
    import numpy as np

    calibration = capture.checked(k)
    doc, z, r, cut = ready.history(k, width)
    stage = capture.capture(k).stage(k)
    new = np.fromfile(
        stage.trace(k), dtype="<f4", count=TRAIN * (width + ready.DIM)
    ).reshape(TRAIN, -1)
    # Guard earlier citation and verdict features but not the 96 old tool requests.
    for j in (0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14):
        if calibration["tokens"][j] != doc["tokens"][j]:
            raise ValueError("Vocabulary mismatch")
    stop = cut - cap.d.GUARD
    zz = np.vstack([new[:, :width], z[:stop], z[cut:]])
    rr = np.vstack([new[:, width:], r[:stop], r[cut:]])
    if len(zz) != TRAIN + GUARDS or stop != ready.TRAIN + cap.PRIMARY + 4 * cap.TRAIN:
        raise ValueError("Changed training guard set")
    return doc["tokens"], calibration["records"][:TRAIN], zz, rr, TRAIN + stop


def checked(k, file=None):
    doc = c.load(file or marker(k), config(k))
    base = origin.checked(k)
    original = base["edits"][origin.PRODUCT]
    indices = doc["indices"]
    if (
        len(indices) != COUNT
        or len({i // 256 for i in indices + base["indices"]}) != COUNT + ready.N
        or set(doc["edits"]) != set(RULES)
        or checksum(model(k)) != doc["model"]
        or doc["model"] == original["model"]
        or not 0 < doc["scale"] < 100
        or not 0 <= doc["error"] < 0.5
        or not 0 <= doc["replay"] < 0.04
    ):
        raise ValueError("Changed action calculation")
    for arm, e in doc["edits"].items():
        if (
            checksum(path(k, arm)) != e["adapter"]
            or e["model"] != doc["model"]
            or any(original[q] != e[q] for q in ("parameters", "bytes"))
            or e["bytes"] != model(k).stat().st_size + path(k, arm).stat().st_size
            or not 0 <= e["hits"] <= TRAIN
            or not 0 <= e["p99"] <= e["guard"] < 100
            or not 0 <= e["drift"] < 0.1
        ):
            raise ValueError("Different policy export")
    return doc


def estimate(logits, delta):
    import numpy as np

    if logits.shape != (TRAIN, 4) or delta.shape != (TRAIN, 17):
        raise ValueError("Wrong calibration shape")
    best = np.argmax(logits + delta[:, [0, 1, 15, 16]], axis=1)
    actions = np.array([2, 2, 3, 0, 3, 0, 0, 0])[np.arange(TRAIN) % 8]
    return int((np.where(best < 2, 0, best) == actions).sum())


def verify_rows(before, after, width, selected, assignment):
    import numpy as np

    old = before.reshape(width, -1)
    new = after.reshape(width, -1)
    mask = np.ones(width, dtype=bool)
    mask[selected] = False
    if not np.array_equal(old[mask], new[mask]) or not np.array_equal(
        new[selected], assignment
    ):
        raise ValueError("Changed comparison or unrelated rows")


def run(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    base = origin.checked(k)
    original = base["edits"][origin.PRODUCT]
    gg = bit_tensors.library()

    def table(file):
        return {v.name: v for v in gg.GGUFReader(str(file)).tensors}

    def layers(file):
        t = table(file)
        values = {
            name: t[f"blk.25.ffn_{name}.weight"]
            for name in ("down", "gate", "up", "norm")
        }
        if any(int(values[name].tensor_type) != 11 for name in ("down", "gate", "up")):
            raise ValueError("Expected Q3_K projections")
        return values

    def tensors(file):
        return {n: v.data for n, v in table(file).items()}

    info, (src, adapter) = cap.stage(k).prior.pack.verify(k)
    tokens, records, z, r, cut = measurements(k, info["widths"][-1])
    joint = layers(src)
    norm = joint["norm"].data.ravel()
    state = ready.reconstruct(
        gg, k, z, r, ready.unpack(gg, joint["down"]), tensors(adapter), cut
    )
    idx = np.r_[0:TRAIN:8, TRAIN : len(state) : 32]
    pre = state * norm
    small = pre[idx].astype("f")
    reproduced = ready.silu(small @ ready.unpack(gg, joint["gate"]).T) * (
        small @ ready.unpack(gg, joint["up"]).T
    )
    replay = float(np.linalg.norm(reproduced - z[idx]) / np.linalg.norm(z[idx]))
    if not 0 <= replay < 0.04:
        raise ValueError(f"Activation mismatch {replay}")
    parent = origin.model(k)
    current = layers(parent)
    mats = tensors(origin.path(k, origin.PRODUCT))
    down = ready.unpack(gg, current["down"])
    a, b = (mats[key] for key in (prior.A, prior.B))
    if (
        len(a) != 32
        or np.any(a[SLOTS])
        or np.any(b[:, SLOTS])
        or not np.array_equal(current["norm"].data.ravel(), norm)
    ):
        raise ValueError("Unexpected initial projections")
    selected = choose(
        z, down + (b.astype("f") @ a.astype("f")) * (8 / len(a)), base["indices"]
    )
    if np.any(a[ready.SLOTS, selected]):
        raise ValueError("Previous channels overlap")
    lib = writer()
    u, v = (lib.quantize(h / norm) for h in train(state, TRAIN))
    kind = gg.GGMLQuantizationType.Q3_K
    units = ready.silu(pre @ gg.dequantize(u, kind).T) * (
        pre @ gg.dequantize(v, kind).T
    )
    if not np.isfinite(units).all() or np.abs(units).max() > np.abs(z).max():
        raise ValueError("Unusual activation")
    weights = table(parent)
    ids = [*tokens, *ready.old.spare.TOOLS]
    token = weights["token_embd.weight"]
    head = gg.dequantize(token.data.reshape(131072, -1)[ids], token.tensor_type).astype(
        float
    )
    head *= weights["output_norm.weight"].data.ravel()
    cols = [0, 1, 15, 16]
    dual = (head.T @ np.linalg.inv(head @ head.T))[:, cols]
    if not np.allclose(head @ dual, np.eye(17)[:, cols], atol=1e-9):
        raise ValueError("Readout constraint failed")
    rms = ready.rms(r).astype(float)
    logits = np.asarray(records)[:, [8, 9, 12, 13]]
    error = float(np.abs((r[:TRAIN] / rms[:TRAIN]) @ head[cols].T - logits).max())
    if not 0 <= error < 0.5:
        raise ValueError(f"Action logits disagree {error}")
    scale = deficit(records)
    strength = scale * np.median(rms[:TRAIN]) / (float(ready.silu(np.array(6.0))) / 8)
    marker(k).parent.mkdir(parents=True, exist_ok=True)
    sha = lib.rewrite(gg, parent, model(k), selected, u, v, down, current)
    fresh = layers(model(k))
    for name, assignment in (("gate", u), ("up", v)):
        verify_rows(
            current[name].data,
            fresh[name].data,
            info["widths"][-1],
            selected,
            assignment,
        )
    edits = {}
    print(k, "Replay, error, uplift", replay, error, scale, flush=True)
    for arm in RULES:
        left, right = a.copy(), b.copy()
        left[:, selected] = 0
        left[SLOTS, selected] = np.eye(COUNT)
        right[:, SLOTS] = (dual @ routes(arm)) * (strength * len(a) / 8)
        params = {**mats, prior.A: left, prior.B: right}
        save_adapter(gg, path(k, arm), params, len(params))
        actual = tensors(path(k, arm))
        if actual.keys() != params.keys() or any(
            not np.array_equal(actual[n], p) for n, p in params.items()
        ):
            raise ValueError("Changed serialized policy")
        delta = (
            units
            @ (head @ actual[prior.B][:, SLOTS].astype(float)).T
            * (8 / len(a))
            / rms
        )
        guards = np.abs(delta[TRAIN:])
        edits[arm] = {
            "model": sha,
            "adapter": checksum(path(k, arm)),
            "bytes": original["bytes"],
            "parameters": original["parameters"],
            "hits": estimate(logits, delta[:TRAIN]),
            "guard": float(guards.max()),
            "p99": float(np.quantile(guards, 0.99)),
            "drift": float(
                max(
                    np.abs(delta[:, 2:15]).max(),
                    np.abs(delta[:, 0] - delta[:, 1]).max(),
                )
            ),
        }
        print(
            k,
            arm,
            *(edits[arm][q] for q in ("hits", "guard", "p99", "drift")),
            flush=True,
        )
    c.save(
        marker(k),
        cfg,
        {
            "edits": edits,
            "replay": replay,
            "error": error,
            "model": sha,
            "indices": selected,
            "scale": scale,
        },
        lambda p: checked(k, p),
    )


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "search-policy-fit-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--search-fit", k),
            (origin.marker(k), capture.capture(k).stage(k).marker(k)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
