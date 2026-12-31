"""Translate full teacher responses into a projection inside the last feed-forward block."""

import math
import sys
from pathlib import Path

import dense_action_capture as ac
import dense_deliberation_fit as prior
from binding_portable import checksum
from width_study import read

b, c, d = ac.b, ac.c, ac.d
JOINT, OPEN, DIRECT, SHUFFLE = RULES = ("joint", "opening", "direct", "shuffle")
PAD, RESET = "pad", "restore"
ARMS = (*RULES, PAD, RESET)
RANK = 32
RIDGE = 0.01


def marker(k):
    return ac.directory(k) / "learned.json"


def path(k, arm):
    if arm not in (*RULES, PAD):
        raise ValueError("Invalid edit")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    return {
        "driver": checksum(Path(__file__)),
        "source": read(ac.marker(k))["digest"],
        "capture": checksum(Path(ac.__file__)),
        "target": checksum(Path(prior.__file__)),
        "export": checksum(Path("rule_vote_rank.py")),
        "layout": k,
        "ridge": RIDGE,
        "rank": RANK,
    }


def targets(ids, records, labels):
    import numpy as np

    out = np.zeros((len(records), len(RULES), len(ids)))
    for j, rec in enumerate(records):
        i, pos, _, y, best, _, s, v, *zs = rec
        if not pos:
            ask = i // 2
            long, short, shuffle = (ids[int(labels[m][ask] < 0)] for m in prior.FIXED)
            wanted = (long, long, short, shuffle)
        else:
            wanted = (y, None, y, y)
        for arm, tok in enumerate(wanted):
            if tok is None:
                continue
            idx = ids.index(tok)
            out[j, arm, idx] = max(0.0, 3 + (v if best == tok else s) - zs[idx])
    if not np.isfinite(out).all():
        raise ValueError("Bad targets")
    return out


def fit(features, guards, y):
    import numpy as np

    if len(features) != len(y) or features.shape[1] != guards.shape[1]:
        raise ValueError("Misaligned design")
    _, s, basis = np.linalg.svd(guards, full_matrices=False)
    basis = basis[s > s[0] * 1e-10]
    x = features - (features @ basis.T) @ basis
    g = x @ x.T
    reg = RIDGE * np.mean(g.diagonal())
    if not reg > 0:
        raise ValueError("No surviving direction")
    g.flat[:: len(g) + 1] += reg
    w = x.T @ np.linalg.solve(g, y.reshape(len(x), -1))
    if not np.isfinite(w).all() or np.max(np.abs(guards @ w)) > 1e-5:
        raise ValueError("Failed guard constraint")
    return w.reshape((features.shape[1], *y.shape[1:]))


def factors(first, second, w, dual):
    import numpy as np

    a = np.zeros((RANK, first.shape[1]))
    z = np.zeros((second.shape[0], RANK))
    a[:4] = first
    z[:, :4] = second * (RANK / 4)
    if w is not None:
        if w.shape != (first.shape[1], dual.shape[1]):
            raise ValueError("Mismatched directions")
        for j, col in enumerate(w.T, 4):
            if not np.any(col):
                continue
            v = dual[:, j - 4] * (RANK / 8)
            r = math.sqrt(np.linalg.norm(v) / np.linalg.norm(col))
            a[j] = r * col
            z[:, j] = v / r
    a, z = a.astype("<f2"), z.astype("<f2")
    if (
        not np.isfinite(a).all()
        or not np.isfinite(z).all()
        or not np.array_equal(a[:4], first)
        or not np.array_equal(z[:, :4].astype(float) * (4 / RANK), second)
    ):
        raise ValueError("Changed old component")
    return a, z


def checked(k, file=None):
    data = c.load(file or marker(k), config(k))
    src = read(ac.marker(k))["config"]
    extra = (RANK - 4) * (src["width"] + d.DIM)
    if set(data["edits"]) != {*RULES, PAD} or not 0 <= data["logit_error"] <= 0.5:
        raise ValueError("Missing interventions or failed readout")
    for arm, doc in data["edits"].items():
        if (
            doc["parameters"] != src["parameters"] + extra
            or doc["bytes"] != src["bytes"] + 2 * extra
            or doc["model"] != src["model"]
            or checksum(path(k, arm)) != doc["adapter"]
            or not all(
                math.isfinite(doc[x]) and doc[x] >= 0
                for x in ("fit_error", "rounding_error", "guard")
            )
            or (
                arm == PAD
                and any(doc[x] for x in ("fit_error", "rounding_error", "guard"))
            )
        ):
            raise ValueError("Changed deployment")
    return data


def run(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    trace = ac.checked(k)
    ids = trace["tokens"]
    info, (model, adapter) = ac.prior.pack.verify(k)
    width = info["widths"][-1]
    gg = bit_tensors.library()
    tensors = {v.name: v for v in gg.GGUFReader(str(model)).tensors}
    rd = gg.GGUFReader(str(adapter))
    mats = {v.name: v.data for v in rd.tensors}
    first, second = (mats[q].astype(float) for q in (prior.A, prior.B))
    if (
        "output.weight" in tensors
        or rd.fields[gg.Keys.Adapter.LORA_ALPHA].contents() != 8
        or len(mats) != 32
        or first.shape != (4, width)
        or second.shape != (d.DIM, 4)
    ):
        raise ValueError("Unexpected model")
    token = tensors["token_embd.weight"]
    head = gg.dequantize(token.data.reshape(131072, -1)[ids], token.tensor_type).astype(
        float
    )
    head *= tensors["output_norm.weight"].data.ravel()
    dual = head.T @ np.linalg.inv(head @ head.T)
    if not np.allclose(head @ dual, np.eye(len(ids)), atol=1e-9):
        raise ValueError("Readouts not independent")
    arr = (
        np.fromfile(ac.trace(k), dtype="<f4").reshape(ac.N, width + d.DIM).astype(float)
    )
    scale = np.sqrt(np.mean(arr[:, width:] ** 2, axis=1) + 1e-5)
    scores = np.array([s[8:] for s in trace["records"]])
    approx = arr[:, width:] @ head.T / scale[:, None]
    err = float(np.abs(approx - scores).max())
    if not 0 <= err <= 0.5:
        raise ValueError(f"Wrong student logits {err}")
    normalized = arr[:, :width] / scale[:, None]
    n = ac.N - d.GUARD
    labels = prior.targets(
        list(b.cases.cases())[: d.TRAIN], b.checked(b.TEACHER)[1]["trials"]
    )
    targets_all = targets(ids, trace["records"][:n], labels)
    directions = fit(normalized[:n], normalized[n:], targets_all)
    edits = {}
    for arm in (*RULES, PAD):
        index = RULES.index(arm) if arm != PAD else None
        w = directions[:, index] if arm != PAD else None
        a, z = factors(first, second, w, dual)
        file = path(k, arm)
        save_adapter(gg, file, {**mats, prior.A: a, prior.B: z}, len(mats))
        actual = (
            (normalized @ a[4:].astype(float).T)
            @ (head @ z[:, 4:].astype(float)).T
            * (8 / RANK)
        )
        intended = normalized @ w if w is not None else np.zeros_like(actual)
        target = targets_all[:, index] if w is not None else np.zeros_like(actual[:n])
        edits[arm] = {
            "model": info["model"],
            "adapter": checksum(file),
            "parameters": info["parameters"] + (RANK - 4) * (d.DIM + width),
            "bytes": model.stat().st_size + file.stat().st_size,
            "rounding_error": float(np.abs(actual - intended).max()),
            "fit_error": float(np.mean((intended[:n] - target) ** 2) ** 0.5),
            "guard": float(np.abs(actual[n:]).max()),
        }
        print(
            "Verified", k, arm, edits[arm]["fit_error"], edits[arm]["guard"], flush=True
        )
    c.save(
        marker(k), cfg, {"logit_error": err, "edits": edits}, lambda f: checked(k, f)
    )


def jobs():
    from campaign import Work

    for k in ac.FILES:
        yield Work(
            f"action-fit-{k}",
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--action-fit", k),
            (ac.marker(k),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
