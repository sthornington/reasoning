"""Test whether a verdict write intrudes on a later digit and guard that position."""

import sys
from pathlib import Path

import dense_clutter_control as control
from binding_portable import checksum
from width_study import read

base, t = control.fit, control.t
cap, spare, prior, c = base.cap, base.spare, base.prior, base.c
FILES = base.FILES
FIRST, LATER = RULES = ("first-digits", "later-digits")
RESET = "revert"
ARMS = (*RULES, RESET)
SLOTS = slice(21, 23)
COUNT = base.TRAIN


def marker(k):
    return base.marker(k).parent / "digits" / "repair.json"


def path(k, arm):
    if arm not in RULES:
        raise ValueError("No such edit")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    source, joint, tr, _ = cap.models(k)
    return {
        "code": checksum(Path(__file__)),
        "base": base.config(k),
        "file": read(base.marker(k))["digest"],
        "full": read(source.marker(k))["digest"],
        "route": read(tr.marker(k, joint.JOINT, t.BOUND))["digest"],
        "runtime": checksum(Path(control.__file__)),
    }


def sites(arm):
    digits = {FIRST: (2, 6), LATER: (3, 8)}[arm]
    return [10 * i + j for i in range(2 * COUNT) for j in digits]


def forecast(scores, labels):
    import numpy as np

    if (
        scores.shape != (COUNT, 10, 15)
        or labels.shape != (COUNT, 10)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected complete paired responses")
    wanted = np.take_along_axis(scores, labels[:, :, None], axis=-1)[:, :, 0]
    excess = scores[:, :, :2].max(axis=2) - wanted
    late = excess[:, 1:] > 0
    return np.where(late.any(axis=1), late.argmax(axis=1) + 1, 0).tolist()


def checked(k, file=None):
    data = c.load(file or marker(k), config(k))
    spec = base.checked(k)["edits"][base.TEACHER]
    if (
        set(data["edits"]) != set(RULES)
        or set(data["flags"]) != {*RULES, *base.RULES, "joint"}
        or not 0 <= data["relative"] <= 0.1
    ):
        raise ValueError("Missing prediction")
    for indices in data["flags"].values():
        if len(indices) != COUNT or any(
            type(i) is not int or not 0 <= i <= 9 for i in indices
        ):
            raise ValueError("Changed trajectory length")
    for arm, doc in data["edits"].items():
        if (
            any(doc[key] != spec[key] for key in ("model", "bytes", "parameters"))
            or path(k, arm).stat().st_size != base.path(k, base.TEACHER).stat().st_size
            or checksum(path(k, arm)) != doc["adapter"]
            or not all(0 <= doc[key] <= 0.1 for key in ("guard", "rounding", "drift"))
            or not 0 <= doc["rmse"] < 100
        ):
            raise ValueError("Failed deployment check")
    return data


def run(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    capture = cap.stage(k)
    source, joint, tr, _ = cap.models(k)
    spec = base.checked(k)["edits"][base.TEACHER]
    fresh = cap.check(k)
    trace = source.checked(k)
    info, (model, adapter) = capture.prior.pack.verify(k)
    if trace["tokens"] != fresh["tokens"]:
        raise ValueError("Incompatible vocabularies")
    width = info["widths"][-1]

    def arrays(reader):
        a = (
            np.fromfile(reader.trace(k), dtype="<f4")
            .reshape(reader.N, width + base.d.DIM)
            .astype(float)
        )
        x = a[:, :width]
        scale = np.sqrt(np.mean(a[:, width:] ** 2, axis=1) + 1e-5)
        return x, x / scale[:, None]

    a, x = arrays(source)
    b, u = arrays(capture)
    discrepancy = float(
        np.linalg.norm(a[:3200:20] - b[:COUNT]) / np.linalg.norm(b[:COUNT])
    )
    gg = bit_tensors.library()
    weights = {v.name: v for v in gg.GGUFReader(str(model)).tensors}
    ids = [*fresh["tokens"], *spare.TOOLS]
    token = weights["token_embd.weight"]
    head = gg.dequantize(token.data.reshape(131072, -1)[ids], token.tensor_type).astype(
        float
    )
    head *= weights["output_norm.weight"].data.ravel()
    dual = (head.T @ np.linalg.inv(head @ head.T))[:, :2]
    if not np.allclose(head @ dual, np.eye(len(ids))[:, :2], atol=1e-9):
        raise ValueError("Incorrect readout map")

    def mats(file):
        return {v.name: v.data for v in gg.GGUFReader(str(file)).tensors}

    rows = tr.checked(k, joint.JOINT, t.BOUND)[1]["trials"][t.FIRST]["rows"][:COUNT]
    votes = [
        source.b.cases.score(q, z, 24)
        for q, z in zip(list(source.b.cases.cases())[:COUNT], rows, strict=True)
    ]
    if any(v not in ("YES", "NO") for v, _, _ in votes):
        raise ValueError("Joint opening unavailable")
    idx = np.array([20 * i + 10 * (v == "NO") for i, (v, _, _) in enumerate(votes)])[
        :, None
    ] + np.arange(10)
    labels = np.asarray(
        [trace["tokens"].index(trace["records"][j][3]) for j in idx.ravel()]
    ).reshape(COUNT, 10)
    full = np.asarray([s[8:] for s in trace["records"]])

    def predict(values):
        change = spare.response(
            x, head[:-2], values[prior.A], values[prior.B], slice(4, None)
        )
        return forecast((full + change)[idx], labels)

    flags = {"joint": predict(mats(adapter))}
    for arm in base.RULES:
        flags[arm] = predict(mats(base.path(k, arm)))
    original = mats(base.path(k, base.TEACHER))
    first, second = original[prior.A], original[prior.B]
    write = spare.response(x, head[:2], first, second, spare.SLOTS)
    append = cap.parent.isolated(spare)
    append.SLOTS = SLOTS
    guards = u[: cap.PRIMARY + cap.PROTECTED]
    edits = {}
    marker(k).parent.mkdir(exist_ok=True)
    for arm in RULES:
        selected = sites(arm)
        update = joint.fit(x[selected], guards, -write[selected])
        left, right = append.append(first, second, update, dual)
        if not np.array_equal(left[:21], first[:21]) or not np.array_equal(
            right[:, :21], second[:, :21]
        ):
            raise ValueError("Previous slots changed")
        new = {**original, prior.A: left, prior.B: right}
        save_adapter(gg, path(k, arm), new, len(new))
        reloaded = mats(path(k, arm))
        if any(not np.array_equal(value, reloaded[key]) for key, value in new.items()):
            raise ValueError("Adapter replay mismatch")
        flags[arm] = predict(reloaded)
        dx = spare.response(x, head, left, right, SLOTS)
        keep = spare.response(guards, head, left, right, SLOTS)
        edits[arm] = {
            **{v: spec[v] for v in ("parameters", "bytes", "model")},
            "adapter": checksum(path(k, arm)),
            "guard": float(np.abs(keep).max()),
            "drift": float(np.abs(dx[:, 2:]).max()),
            "rounding": float(np.abs(dx[:, :2] - x @ update).max()),
            "rmse": float(np.mean((dx[selected, :2] + write[selected]) ** 2) ** 0.5),
        }
        print(
            "Late intrusions",
            k,
            arm,
            sum(bool(i) for i in flags[arm]),
            edits[arm]["guard"],
            flush=True,
        )
    c.save(
        marker(k),
        cfg,
        {"edits": edits, "flags": flags, "relative": discrepancy},
        lambda p: checked(k, p),
    )


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "digit-fit-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--digit-fit", k),
            (base.marker(k), control.stage(k).marker(k, base.TEACHER, t.BOUND)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
