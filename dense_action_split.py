"""Disentangle response readiness from signed choice in two adapter components."""

import math
import sys
from pathlib import Path

import dense_action_fit as joint
from binding_portable import checksum
from width_study import read

ac, c, d, prior = joint.ac, joint.c, joint.d, joint.prior
SPLIT, LEVEL, SIGN, SHUFFLE = RULES = ("split", "level", "sign", "random")
RESET = "reopen"
ARMS = (*RULES, RESET)


def marker(k):
    return ac.directory(k) / "split" / "learned.json"


def path(k, arm):
    if arm not in RULES:
        raise ValueError("Unknown rule")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    return {
        "driver": checksum(Path(__file__)),
        "parent": joint.config(k),
        "baseline": read(joint.marker(k))["digest"],
    }


def targets(rows, labels):
    import numpy as np

    y = np.zeros((len(rows), len(RULES), 2))
    for j, rec in enumerate(rows):
        if rec[1] != 0:
            continue
        i = rec[0] // 2
        yes, no = rec[8:10]
        shift = rec[6] + 1.5 - (yes + no) / 2
        for index, rule in enumerate(RULES):
            group = prior.SHUFFLE if rule == SHUFFLE else prior.LONG
            level = 0 if rule == SIGN else shift
            change = 0 if rule == LEVEL else (3 * labels[group][i] - (yes - no)) / 2
            y[j, index] = [level + change, level - change]
    return y


def replace(first, second, update, dual):
    import numpy as np

    a, b = first.copy(), second.copy()
    x, z = joint.factors(
        first[:4].astype(float),
        second[:, :4].astype(float) * (4 / joint.RANK),
        update,
        dual,
    )
    a[4:6] = x[4:6]
    b[:, 4:6] = z[:, 4:6]
    keep = [0, 1, 2, 3, *range(6, joint.RANK)]
    if not np.array_equal(a[keep], first[keep]) or not np.array_equal(
        b[:, keep], second[:, keep]
    ):
        raise ValueError("Changed other factors")
    return a, b


def forecast(x, head, a, b, rows, gold):
    import numpy as np

    j = np.arange(0, 2 * ac.STEPS * len(gold), 2 * ac.STEPS)
    points = np.asarray([rows[i] for i in j])
    delta = (
        x[j]
        @ a[4:].astype(float).T
        @ (head[:2] @ b[:, 4:].astype(float)).T
        * (8 / joint.RANK)
    )
    z = points[:, 8:10] + delta
    correct = (z[:, 0] - z[:, 1]) * np.array(gold) > 0
    reached = z.max(axis=1) >= points[:, 6]
    return [int(correct.sum()), int(reached.sum()), int((correct & reached).sum())]


def checked(k, file=None):
    rec = c.load(file or marker(k), config(k))
    if set(rec["edits"]) != set(RULES):
        raise ValueError("Incorrect edits")
    before = joint.checked(k)["edits"][joint.JOINT]
    for rule, info in rec["edits"].items():
        if (
            any(before[q] != info[q] for q in ("bytes", "parameters", "model"))
            or path(k, rule).stat().st_size != joint.path(k, joint.JOINT).stat().st_size
            or checksum(path(k, rule)) != info["adapter"]
            or not 0 <= info["drift"] < math.inf
        ):
            raise ValueError("Invalid split")
    for stat in (rec["before"], *(v["approx"] for v in rec["edits"].values())):
        if (
            len(stat) != 3
            or not 0 <= stat[2] <= min(stat[:2]) <= max(stat[:2]) <= d.TRAIN
        ):
            raise ValueError("Invalid predictions")
    return rec


def run(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    data = ac.checked(k)
    specs = joint.checked(k)["edits"][joint.JOINT]
    info, (model, _) = ac.prior.pack.verify(k)
    width = info["widths"][-1]
    arr = (
        np.fromfile(ac.trace(k), dtype="<f4").reshape(ac.N, width + d.DIM).astype(float)
    )
    x = arr[:, :width] / np.sqrt(np.mean(arr[:, width:] ** 2, axis=1) + 1e-5)[:, None]
    n = ac.N - d.GUARD
    labels = prior.targets(
        list(ac.b.cases.cases())[: d.TRAIN], ac.b.checked(ac.b.TEACHER)[1]["trials"]
    )
    rows = data["records"][:n]
    fitted = joint.fit(x[:n], x[n:], targets(rows, labels))
    gg = bit_tensors.library()
    tensors = {v.name: v for v in gg.GGUFReader(str(model)).tensors}
    token = tensors["token_embd.weight"]
    head = gg.dequantize(
        token.data.reshape(131072, -1)[data["tokens"]], token.tensor_type
    ).astype(float)
    head *= tensors["output_norm.weight"].data.ravel()
    dual = (head.T @ np.linalg.inv(head @ head.T))[:, :2]
    if not np.allclose(head @ dual, np.eye(len(head))[:, :2], atol=1e-9):
        raise ValueError("Nonorthogonal correction")
    mats = {
        v.name: v.data for v in gg.GGUFReader(str(joint.path(k, joint.JOINT))).tensors
    }
    first, second = (mats[j] for j in (prior.A, prior.B))
    if first.shape != (joint.RANK, width) or second.shape != (d.DIM, joint.RANK):
        raise ValueError("Unexpected factor shapes")
    marker(k).parent.mkdir(exist_ok=True)
    before = forecast(x, head, first, second, rows, labels[prior.LONG])
    edits = {}
    for idx, arm in enumerate(RULES):
        a, z = replace(first, second, fitted[:, idx], dual)
        dest = path(k, arm)
        save_adapter(gg, dest, {**mats, prior.A: a, prior.B: z}, len(mats))
        residual = (
            x[n:]
            @ a[4:].astype(float).T
            @ (head @ z[:, 4:].astype(float)).T
            * (8 / joint.RANK)
        )
        edits[arm] = {
            **{j: specs[j] for j in ("bytes", "parameters", "model")},
            "adapter": checksum(dest),
            "approx": forecast(x, head, a, z, rows, labels[prior.LONG]),
            "drift": float(np.abs(residual).max()),
        }
        print("Verified split", k, arm, before, edits[arm]["approx"], flush=True)
    c.save(marker(k), cfg, {"before": before, "edits": edits}, lambda p: checked(k, p))


def jobs():
    from campaign import Work

    for k in ac.FILES:
        yield Work(
            f"actions-split-fit-{k}",
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--split-action", k),
            (joint.marker(k),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
