"""Repair missed lookup starts in two unused slots of the Joint response adapter."""

import math
import random
import sys
from pathlib import Path

import dense_action_fit as joint
import dense_action_parent as parent
from binding_portable import checksum
from width_study import read

ac, c, d, prior = joint.ac, joint.c, joint.d, joint.prior
FILES = ("peak-23", "even-23")
REQUEST, FACT, PERMUTE = RULES = ("request", "fact", "permute")
RESET = "revert"
ARMS = (*RULES, RESET)
TOOLS = tuple(d.CALIB.cases.WORDS[v][0] for v in ("FACT", "WEB"))
SLOTS = slice(4 + ac.TOKENS, 6 + ac.TOKENS)
SEED = 1861259


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown compact file")
    return ac.directory(k) / "requests" / "learned.json"


def path(k, arm):
    if arm not in RULES:
        raise ValueError("Unknown tool correction")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    marker(k)
    return {
        "driver": checksum(Path(__file__)),
        "parent": joint.config(k),
        "baseline": read(joint.marker(k))["digest"],
        "fit": checksum(Path(joint.__file__)),
        "wide": read(parent.stages()[0].marker(parent.KEY))["digest"],
        "control": checksum(Path(parent.__file__)),
        "guards": read(d.CALIB.INPUTS)["digest"],
        "seed": SEED,
    }


def select(labels, rows, wide):
    """Only train on a missed call with an independently correct Wide opening."""
    return [
        j
        for j, (y, before, ref) in enumerate(zip(labels, rows, wide, strict=True))
        if y in TOOLS and before[4] != y == ref[4]
    ]


def counts(labels, predicted):
    pairs = list(zip(labels, predicted, strict=True))
    return [sum(y == token == p for y, p in pairs) for token in TOOLS]


def training(data, reference):
    rows, wide = (x["records"][-d.GUARD :] for x in (data, reference))
    labels = [y for _, y in d.CALIB.inputs()[: d.GUARD]]
    if (
        data["tokens"] != reference["tokens"]
        or [v[:4] for v in rows] != [v[:4] for v in wide]
        or any(v[1] != 0 or v[3] != -1 for v in rows)
        or [labels.count(token) for token in TOOLS] != [72, 12]
    ):
        raise ValueError("Mismatched training guards")
    selected = select(labels, rows, wide)
    summary = {
        "before": counts(labels, [v[4] for v in rows]),
        "wide": counts(labels, [v[4] for v in wide]),
        "selected": [sum(labels[i] == t for i in selected) for t in TOOLS],
    }
    if not all(summary["selected"]):
        raise ValueError("Missing lookup type")
    return rows, labels, selected, summary


def targets(rows, labels, scores):
    """scores contains the two original tool logits plus the Joint write."""
    import numpy as np

    permuted = list(labels)
    random.Random(SEED).shuffle(permuted)
    y = np.zeros((len(rows), len(RULES), 2))
    for j, (row, label, mixed, pair) in enumerate(
        zip(rows, labels, permuted, scores, strict=True)
    ):
        for arm, token in enumerate((label, TOOLS[0], mixed)):
            index = TOOLS.index(token)
            competitor = row[7] if row[4] == token else row[6]
            y[j, arm, index] = max(0.0, 3 + competitor - pair[index])
    return y


def append(first, second, update, dual):
    import numpy as np

    if np.any(first[SLOTS]) or np.any(second[:, SLOTS]):
        raise ValueError("Occupied lookup slots")
    a, z = joint.factors(
        first[:4].astype(float),
        second[:, :4].astype(float) * (4 / joint.RANK),
        update,
        dual,
    )
    out, dest = first.copy(), second.copy()
    out[SLOTS] = a[4:6]
    dest[:, SLOTS] = z[:, 4:6]
    return out, dest


def response(x, head, a, z, slots):
    return (
        x
        @ a[slots].astype(float).T
        @ (head @ z[:, slots].astype(float)).T
        * (8 / joint.RANK)
    )


def forecast(labels, rows, scores):
    """Compare both tool logits to each other and to the original strongest rival."""
    predicted = []
    for row, pair in zip(rows, scores, strict=True):
        i = int(pair[1] > pair[0])
        rival = row[7] if row[4] == TOOLS[i] else row[6]
        predicted.append(TOOLS[i] if pair[i] > rival else None)
    return counts(labels, predicted)


def checked(k, file=None):
    rec = c.load(file or marker(k), config(k))
    specs = joint.checked(k)["edits"][joint.JOINT]
    if set(rec["edits"]) != set(RULES) or not 0 <= rec["logit_error"] <= 0.5:
        raise ValueError("Missing rule or incorrect tool logits")
    for rule, info in rec["edits"].items():
        if (
            any(specs[q] != info[q] for q in ("bytes", "parameters", "model"))
            or path(k, rule).stat().st_size != joint.path(k, joint.JOINT).stat().st_size
            or checksum(path(k, rule)) != info["adapter"]
            or not all(
                0 <= info[q] <= 0.1 for q in ("guard", "rounding_error", "preservation")
            )
            or not all(0 <= info[q] < math.inf for q in ("fit_error", "response"))
        ):
            raise ValueError("Changed deployment or failed preservation check")
    for stat in (
        rec["before"],
        rec["wide"],
        rec["selected"],
        *(v["approx"] for v in rec["edits"].values()),
    ):
        if len(stat) != 2 or not 0 <= stat[0] <= 72 or not 0 <= stat[1] <= 12:
            raise ValueError("Invalid lookup counts")
    for a, b, n in zip(rec["before"], rec["wide"], rec["selected"], strict=True):
        if not max(1, b - a) <= n <= b:
            raise ValueError("Invalid lookup selection")
    return rec


def run(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    data = ac.checked(k)
    reference = parent.stages()[0].checked(parent.KEY)
    rows, labels, selected, summary = training(data, reference)
    specs = joint.checked(k)["edits"][joint.JOINT]
    info, (model, _) = ac.prior.pack.verify(k)
    width = info["widths"][-1]
    arr = (
        np.fromfile(ac.trace(k), dtype="<f4").reshape(ac.N, width + d.DIM).astype(float)
    )
    arr /= np.sqrt(np.mean(arr[:, width:] ** 2, axis=1) + 1e-5)[:, None]
    x = arr[:, :width]
    n = ac.N - d.GUARD
    gg = bit_tensors.library()
    tensors = {v.name: v for v in gg.GGUFReader(str(model)).tensors}
    ids = [*data["tokens"], *TOOLS]
    token = tensors["token_embd.weight"]
    head = gg.dequantize(token.data.reshape(131072, -1)[ids], token.tensor_type).astype(
        float
    )
    head *= tensors["output_norm.weight"].data.ravel()
    dual = (head.T @ np.linalg.inv(head @ head.T))[:, -2:]
    if not np.allclose(head @ dual, np.eye(len(ids))[:, -2:], atol=1e-9):
        raise ValueError("Nonorthogonal lookup channels")
    mats = {
        v.name: v.data for v in gg.GGUFReader(str(joint.path(k, joint.JOINT))).tensors
    }
    first, second = (mats[j] for j in (prior.A, prior.B))
    if first.shape != (joint.RANK, width) or second.shape != (d.DIM, joint.RANK):
        raise ValueError("Unexpected Joint factors")
    original = arr[n:, width:] @ head[-2:].T
    error = max(
        abs(float(original[i, TOOLS.index(row[j])]) - row[j + 2])
        for i, row in enumerate(rows)
        for j in (4, 5)
        if row[j] in TOOLS
    )
    if not 0 <= error <= 0.5:
        raise ValueError("Lookup scores disagree with the original file")
    scores = original + response(x[n:], head[-2:], first, second, slice(4, None))
    y = targets(
        [rows[j] for j in selected], [labels[j] for j in selected], scores[selected]
    )
    pick = np.asarray(selected) + n
    protected = np.setdiff1d(np.arange(n, ac.N), pick)
    fit_rows = np.r_[0:n, pick]
    updates = joint.fit(x[fit_rows], x[protected], np.pad(y, ((n, 0), (0, 0), (0, 0))))
    marker(k).parent.mkdir(exist_ok=True)
    edits = {}
    for index, arm in enumerate(RULES):
        update = updates[:, index]
        a, z = append(first, second, update, dual)
        dest = path(k, arm)
        save_adapter(gg, dest, {**mats, prior.A: a, prior.B: z}, len(mats))
        delta = response(x, head, a, z, SLOTS)
        calls = delta[:, -2:]
        edits[arm] = {
            **{key: specs[key] for key in ("model", "parameters", "bytes")},
            "adapter": checksum(dest),
            "approx": forecast(labels, rows, scores + calls[n:]),
            "guard": float(np.abs(delta[protected]).max()),
            "rounding_error": float(np.abs(calls - x @ update).max()),
            "preservation": float(np.abs(delta[:, :-2]).max()),
            "response": float(np.abs(calls[:n]).max()),
            "fit_error": float(np.mean((calls[pick] - y[:, index]) ** 2) ** 0.5),
        }
        print("Tool training", k, arm, summary, edits[arm]["approx"], flush=True)
    doc = {**summary, "logit_error": error, "edits": edits}
    c.save(marker(k), cfg, doc, lambda p: checked(k, p))


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            f"request-fit-{k}",
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--request-fit", k),
            (joint.marker(k), parent.stages()[0].marker(parent.KEY), d.CALIB.INPUTS),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
