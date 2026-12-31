"""Translate the measured station comparison into unused rank terms without adding bytes."""

import sys
from pathlib import Path

import dense_response_fit as old
import dense_selector_probe as probes
from binding_portable import checksum
from width_study import read

cap, c, t, spare, prior, base = old.cap, old.c, old.t, old.spare, old.prior, old.base
FILES = base.FILES
trial = probes.trial
cases = trial.cases
TRAIN = cases.HALF
DIRECT, DONOR, WRONG, BIAS = RULES = ("direct", "distill", "wrong-month", "offset")
RESET = "revert"
ARMS = (*RULES, RESET)


def marker(k):
    return base.marker(k).parent / "station-edit" / "fit.json"


def path(k, arm):
    if arm not in RULES:
        raise ValueError("Invalid station edit")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    return {
        "study": checksum(Path(__file__)),
        "parent": old.config(k),
        "reference": checksum(Path(old.__file__)),
        "station": checksum(Path(trial.__file__)),
        "data": read(cases.READY)["digest"],
        "features": [
            read(trial.capture().stage(key).marker(key))["digest"]
            for key in (k, cap.WIDE)
        ],
    }


def targets(current, donor, truth):
    import numpy as np

    if any(
        v.shape != (TRAIN,) or not np.isfinite(v).all() for v in (current, donor, truth)
    ) or not np.all(np.abs(truth) == 1):
        raise ValueError("Unexpected target size")
    swapped = truth[np.arange(TRAIN) ^ 1]
    if np.count_nonzero(swapped != truth) != TRAIN // 2 or truth.sum() != 0:
        raise ValueError("Unmatched month changes")
    return np.stack(
        (
            3 * truth - current,
            donor - current,
            3 * swapped - current,
            np.zeros_like(current) - current.mean(),
        ),
        axis=1,
    )


def solve(x, guards, shifts):
    import numpy as np

    gram = guards @ guards.T
    gram.flat[:: len(gram) + 1] += 1e-7
    p = x - (x @ guards.T) @ np.linalg.solve(gram, guards)
    g = p @ p.T
    reg = 0.01 * (g.diagonal().mean() - g.mean())
    if not reg > 0:
        raise ValueError("No variation")
    g.flat[:: len(g) + 1] += reg
    w = p.T @ np.linalg.solve(g, shifts)
    if not np.isfinite(w).all() or np.abs(guards @ w).max() > 0.01:
        raise ValueError("Guard projection failed")
    return w


def checked(k, file=None):
    doc = c.load(file or marker(k), config(k))
    joint = cap.models(k)[1]
    baseline = joint.checked(k)["edits"][joint.JOINT]
    if set(doc["edits"]) != set(RULES) or not 0 <= doc["error"] <= 0.5:
        raise ValueError("Incomplete transfer")
    for arm, edit in doc["edits"].items():
        if (
            any(edit[key] != baseline[key] for key in ("model", "bytes", "parameters"))
            or path(k, arm).stat().st_size != joint.path(k, joint.JOINT).stat().st_size
            or checksum(path(k, arm)) != edit["adapter"]
            or not all(0 <= edit[key] <= 0.1 for key in ("guard", "rounding", "drift"))
            or not 0 <= edit["rmse"] < 100
            or not 0 <= edit["right"] <= TRAIN
        ):
            raise ValueError("Failed physical transfer")
    return doc


def run(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    capture = trial.capture().stage(k)
    source = cap.models(k)[0]
    doc, _ = trial.capture_record(k)
    truth = np.array([q[-1] for q in probes.labels()[:TRAIN]])
    wide, _ = trial.capture_record(cap.WIDE)
    cap.check(k)
    before = source.checked(k)
    if (
        doc["tokens"] != wide["tokens"]
        or doc["tokens"] != before["tokens"]
        or [r[:2] for r in doc["records"]] != [r[:2] for r in wide["records"]]
    ):
        raise ValueError("Mismatched features")
    info, (model, adapter) = capture.prior.pack.verify(k)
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
    mats = {v.name: v.data for v in gg.GGUFReader(str(adapter)).tensors}
    first, second = (mats[key] for key in (prior.A, prior.B))
    if first.shape != (32, width) or second.shape != (base.d.DIM, 32):
        raise ValueError("Incompatible adapter")
    arr = (
        np.fromfile(capture.trace(k), dtype="<f4", count=TRAIN * (width + base.d.DIM))
        .reshape(TRAIN, width + base.d.DIM)
        .astype(float)
    )
    arr /= np.sqrt(np.mean(arr[:, width:] ** 2, axis=1) + 1e-5)[:, None]
    x = arr[:, :width]
    rows = doc["records"][:TRAIN]
    score = arr[:, width:] @ head[:-2].T
    error = float(np.abs(score - np.asarray([v[8:] for v in rows])).max())
    if not 0 <= error <= 0.5:
        raise ValueError(f"Bad activation readout {error}")
    old = (
        np.fromfile(source.trace(k), dtype="<f4")
        .reshape(source.N, width + base.d.DIM)
        .astype(float)
    )
    old /= np.sqrt(np.mean(old[:, width:] ** 2, axis=1) + 1e-5)[:, None]
    rest = old[:3200, :width].reshape(320, 10, width)[:, 2:].reshape(-1, width)
    guard = (
        np.fromfile(cap.stage(k).trace(k), dtype="<f4")
        .reshape(cap.N, -1)[cap.PRIMARY : cap.PRIMARY + cap.PROTECTED]
        .astype(float)
    )
    guard /= np.sqrt(np.mean(guard[:, width:] ** 2, axis=1) + 1e-5)[:, None]
    guards = np.vstack((guard[:, :width], rest))
    if guards.shape != (3296, width):
        raise ValueError("Different protected histories")
    current = np.asarray(base.margins(rows))
    donor = np.asarray(base.margins(wide["records"][:TRAIN]))
    y = targets(current, donor, truth)
    learnt = solve(x, guards, y)
    edits = {}
    marker(k).parent.mkdir(exist_ok=True)
    for j, arm in enumerate(RULES):
        update = np.stack((learnt[:, j], -learnt[:, j]), axis=-1) / 2
        a, z = spare.append(first, second, update, dual)
        dest = path(k, arm)
        new = {**mats, prior.A: a, prior.B: z}
        save_adapter(gg, dest, new, len(new))
        actual = {v.name: v.data for v in gg.GGUFReader(str(dest)).tensors}
        if set(new) != set(actual) or any(
            not np.array_equal(v, actual[name]) for name, v in new.items()
        ):
            raise ValueError("Changed exported tensors")
        left, right = actual[prior.A], actual[prior.B]
        delta = spare.response(x, head, left, right, spare.SLOTS)
        keep = spare.response(guards, head, left, right, spare.SLOTS)
        effect = delta[:, 0] - delta[:, 1]
        hits = int(((current + effect) * truth > 0).sum())
        edits[arm] = {
            **{v: info[v] for v in ("model", "parameters", "bytes")},
            "adapter": checksum(dest),
            "guard": float(np.abs(keep).max()),
            "drift": float(np.abs(delta[:, 2:]).max()),
            "rounding": float(np.abs(delta[:, :2] - x @ update).max()),
            "rmse": float(np.mean((effect - y[:, j]) ** 2) ** 0.5),
            "right": hits,
        }
        print(
            "Fitting estimate", k, arm, hits, "guard", edits[arm]["guard"], flush=True
        )
    c.save(marker(k), cfg, {"edits": edits, "error": error}, lambda p: checked(k, p))


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "station-fit-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--station-fit", k),
            (
                cap.stage(k).marker(k),
                trial.capture().stage(k).marker(k),
                trial.capture().stage(cap.WIDE).marker(cap.WIDE),
                cap.models(k)[0].marker(k),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
