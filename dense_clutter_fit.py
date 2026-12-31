"""Fit paired differences on noisy prompts and keep the original adapter budget."""

import math
import sys
from pathlib import Path

import dense_clutter_capture as cap
import dense_request_fit as spare
from binding_portable import checksum
from width_study import read

FILES = (cap.GUIDED, cap.PEAK)
MATCH, MEAN, ROTATE, TEACHER = RULES = ("match", "mean", "rotate", "teacher")
RESET = "revert"
ARMS = (*RULES, RESET)
c, d, prior = spare.c, spare.d, spare.prior
TRAIN = cap.TRAIN


def marker(k):
    if k not in FILES:
        raise ValueError("Unexpected intervention")
    return cap.stage(k).directory(k) / "learned.json"


def path(k, arm):
    if arm not in RULES:
        raise ValueError("Unknown edit")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    f = cap.models(k)[1]
    return {
        "driver": checksum(Path(__file__)),
        "data": read(cap.stage(k).marker(k))["digest"],
        "input": read(cap.cases.READY)["digest"],
        "adapter": read(f.marker(k))["digest"],
        "layout": k,
        "code": [checksum(Path(v.__file__)) for v in (cap, cap.cases, spare, f, prior)],
        "writer": checksum(Path("rule_vote_rank.py")),
        "teacher": read(d.b.marker(d.b.TEACHER))["digest"],
        "ridge": f.RIDGE,
    }


def labels():
    items = list(d.b.cases.cases())[:TRAIN]
    teacher = d.b.checked(d.b.TEACHER)[1]["trials"]
    truth = prior.targets(items, teacher)[prior.LONG]
    for i, q in enumerate(items):
        other = items[i ^ 1]
        if (
            q["above"] == other["above"]
            or truth[i] != -truth[i ^ 1]
            or any(
                q[k] != other[k] for k in ("identity", "side", "step", "value", "card")
            )
        ):
            raise ValueError("Unmatched reversal")
    return truth


def margins(rows):
    return [r[8] - r[9] for r in rows]


def targets(clean, noisy, truth):
    import numpy as np

    clean, noisy, truth = (np.asarray(v, dtype=float) for v in (clean, noisy, truth))
    if (
        not (len(clean) == len(noisy) == len(truth))
        or not len(clean)
        or len(clean) % 2
        or not np.all(truth[::2] == -truth[1::2])
        or not np.all(np.abs(truth) == 1)
    ):
        raise ValueError("Unmatched training pairs")
    shift = clean - noisy
    z = np.column_stack(
        [
            shift,
            np.full(len(clean), shift.mean()),
            clean[np.arange(len(clean)) ^ 1] - noisy,
            3 * truth - noisy,
        ]
    )
    if not np.isfinite(z).all():
        raise ValueError("Bad margin")
    return np.stack([z, -z], axis=-1) * 0.5


def checked(k, file=None):
    doc = c.load(file or marker(k), config(k))
    f = cap.models(k)[1]
    before = f.checked(k)["edits"][f.JOINT]
    if set(doc["edits"]) != set(RULES) or not 0 <= doc["error"] <= 0.5:
        raise ValueError("Bad edit or score reconstruction")
    for arm, edit in doc["edits"].items():
        if (
            any(edit[key] != before[key] for key in ("model", "parameters", "bytes"))
            or path(k, arm).stat().st_size != f.path(k, f.JOINT).stat().st_size
            or checksum(path(k, arm)) != edit["adapter"]
            or not all(0 <= edit[key] <= 0.1 for key in ("guard", "rounding", "drift"))
            or not math.isfinite(edit["rmse"])
            or edit["rmse"] < 0
            or not 0 <= edit["right"] <= TRAIN
        ):
            raise ValueError("Failed edit or changed cost")
    return doc


def run(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    capture = cap.stage(k)
    f = cap.models(k)[1]
    doc = cap.check(k)
    truth = labels()
    info, (model, base) = capture.prior.pack.verify(k)
    width = info["widths"][-1]
    gg = bit_tensors.library()
    weights = {v.name: v for v in gg.GGUFReader(str(model)).tensors}
    ids = [*doc["tokens"], *spare.TOOLS]
    token = weights["token_embd.weight"]
    head = gg.dequantize(token.data.reshape(131072, -1)[ids], token.tensor_type).astype(
        float
    )
    head *= weights["output_norm.weight"].data.ravel()
    dual = (head.T @ np.linalg.inv(head @ head.T))[:, :2]
    if not np.allclose(head @ dual, np.eye(len(ids))[:, :2], atol=1e-9):
        raise ValueError("Readout constraint failed")
    mats = {v.name: v.data for v in gg.GGUFReader(str(base)).tensors}
    first, second = (mats[key] for key in (prior.A, prior.B))
    if first.shape != (32, width) or second.shape != (d.DIM, 32):
        raise ValueError("Incompatible adapter")
    arr = (
        np.fromfile(capture.trace(k), dtype="<f4")
        .reshape(cap.N, width + d.DIM)
        .astype(float)
    )
    arr /= np.sqrt(np.mean(arr[:, width:] ** 2, axis=1) + 1e-5)[:, None]
    x = arr[:, :width]
    rows = doc["records"]
    score = arr[:, width:] @ head[:-2].T
    error = float(np.abs(score - np.asarray([v[8:] for v in rows])).max())
    if not 0 <= error <= 0.5:
        raise ValueError(f"Bad activation readout {error}")
    guards = np.r_[0:TRAIN, cap.PRIMARY : cap.PRIMARY + cap.PROTECTED]
    selected = slice(TRAIN, 2 * TRAIN)
    noisy = margins(rows[selected])
    y = targets(margins(rows[:TRAIN]), noisy, truth)
    w = f.fit(x[selected], x[guards], y)
    edits = {}
    for j, arm in enumerate(RULES):
        a, z = spare.append(first, second, w[:, j], dual)
        dest = path(k, arm)
        save_adapter(gg, dest, {**mats, prior.A: a, prior.B: z}, len(mats))
        delta = spare.response(x, head, a, z, spare.SLOTS)
        gap = noisy + delta[selected, 0] - delta[selected, 1]
        edits[arm] = {
            **{v: info[v] for v in ("model", "parameters", "bytes")},
            "adapter": checksum(dest),
            "guard": float(np.abs(delta[guards]).max()),
            "rounding": float(np.abs(delta[:, :2] - x @ w[:, j]).max()),
            "drift": float(np.abs(delta[:, 2:]).max()),
            "rmse": float(np.mean((delta[selected, :2] - y[:, j]) ** 2) ** 0.5),
            "right": int(np.sum(gap * truth > 0)),
        }
        print(
            "Paired training estimate",
            k,
            arm,
            edits[arm]["right"],
            edits[arm]["guard"],
            flush=True,
        )
    c.save(marker(k), cfg, {"edits": edits, "error": error}, lambda p: checked(k, p))


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "clutter-fit-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--clutter-fit", k),
            (cap.stage(k).marker(k),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
