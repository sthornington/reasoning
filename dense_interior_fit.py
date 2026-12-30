"""Align the teacher's eight coordinates to a compact feed-forward output."""

import math
import sys
from pathlib import Path

import dense_interior as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p, net, study = t.p, t.p.net, t.p.m
ROOT = t.ROOT / "student"
SEEN = ROOT / "capture.json"
TRACE = ROOT / "capture.bin"
DONE = ROOT / "fit.json"
LAYER = 20
SEED = 374191
BASE, RESET = net.SMALL, p.t.RESET
TRANSFER, SCORE, SELF, SHUFFLE, REVERSE = ARMS = (
    "eight",
    "score",
    "self",
    "shuffle",
    "reverse",
)
ORDER = (BASE, *ARMS, RESET)


def path(k):
    if k not in ORDER:
        raise ValueError("Invalid file")
    return ROOT / (k + ".gguf") if k in ARMS else None


def marker(k):
    path(k)
    return ROOT / (k + ".json")


def inputs():
    return {
        "program": checksum(Path(__file__)),
        "teacher_source": checksum(Path(t.__file__)),
        "net": net.config(BASE),
        "layer": LAYER,
        "train": digest([q.prompt for q in t.panels()[t.FIT]]),
    }


def captured(file=SEEN):
    data = study.load(file, inputs())
    if (
        len(data["rows"]) != p.N
        or not 0 < data["seconds"] < 1e6
        or any(len(u) != 1 for u in data["rows"])
        or TRACE.stat().st_size != p.N * net.stride(BASE) * 4
        or checksum(TRACE) != data["states"]
    ):
        raise ValueError("Incomplete student calibration")
    return data


def capture():
    if SEEN.exists():
        captured()
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    if study.measured(study.FIT)["pair"][0] != LAYER:
        raise ValueError("Different discovery site")
    cfg = inputs()
    before = cfg["net"]["model"]
    if checksum(net.model(BASE)) != before:
        raise ValueError("Changed compact model")
    tmp = TRACE.with_suffix(".partial")
    data = net.execute(BASE, t.panels()[t.FIT], (), tmp, "interior-student-fit")
    if checksum(net.model(BASE)) != before:
        raise ValueError("Changed student")
    tmp.replace(TRACE)
    data["states"] = checksum(TRACE)
    study.save(SEEN, cfg, data, captured)
    print("Verified compact fit panel", p.N, flush=True)


def align(coords, branch, score):
    import numpy as np

    n = len(coords)
    if (
        coords.shape != (n, t.K)
        or branch.ndim != 2
        or len(branch) != n
        or n <= t.K
        or branch.shape[1] < t.K
        or score.shape != (n,)
        or not np.isfinite(score).all()
        or not np.isfinite(coords).all()
        or not np.isfinite(branch).all()
        or np.linalg.norm(score) < 1e-9
    ):
        raise ValueError("Invalid paired fit")
    u, s, vh = np.linalg.svd(coords.T @ branch, full_matrices=False)
    rotation = u @ vh
    if s[-1] <= 1e-10 or not np.allclose(rotation @ rotation.T, np.eye(t.K), atol=1e-9):
        raise ValueError("Unstable alignment")
    norm = np.linalg.norm(branch)
    along = np.outer(score, score @ coords / (score @ score))
    local = branch @ rotation.T
    rng = np.random.default_rng(SEED)
    order = rng.permutation(n)
    shuffled = np.empty_like(coords)
    shuffled[order] = coords[np.roll(order, 1)] * rng.choice([-1, 1], size=(n, 1))
    choices = {
        TRANSFER: coords,
        SCORE: along,
        SELF: local,
        SHUFFLE: shuffled,
        REVERSE: -coords,
    }
    targets = {}
    sign = np.array([1, -1, -1, 1])
    for k, z in choices.items():
        size = np.linalg.norm(z)
        if not 1e-10 < size < math.inf:
            raise ValueError("Null target")
        targets[k] = (z[:, None, :] * sign[None, :, None] * (norm / size)).reshape(
            n * 4, t.K
        )
    if np.allclose(targets[TRANSFER], targets[SHUFFLE]):
        raise ValueError("Invalid permutation")
    return (
        rotation,
        targets,
        {
            "score_share": float(np.sum(along**2) / np.sum(coords**2)),
            "aligned": float(np.sum(s) / (np.linalg.norm(coords) * norm)),
            "self_share": float(np.sum(local**2) / np.sum(branch**2)),
        },
    )


def solve(x, g, targets):
    import numpy as np

    if (
        x.ndim != 2
        or g.ndim != 2
        or x.shape[1] != g.shape[1]
        or len(g) >= x.shape[1]
        or set(targets) != set(ARMS)
        or any(z.shape != (len(x), t.K) for z in targets.values())
    ):
        raise ValueError("Invalid compact fit")
    q = np.linalg.qr(g.T, mode="reduced")[0]
    projected = x - (x @ q) @ q.T
    scale = np.linalg.norm(projected) / math.sqrt(len(x))
    if not 1e-10 < scale < math.inf:
        raise ValueError("Empty projected inputs")
    projected /= scale
    forward = (
        projected.T
        @ np.linalg.solve(
            projected @ projected.T + p.RIDGE * np.eye(len(x)),
            np.column_stack([targets[k] for k in ARMS]),
        )
        / scale
    )
    if not np.isfinite(forward).all() or np.max(abs(g @ forward)) > 1e-6:
        raise ValueError("Tool protection failed")
    result = {}
    for k, w in zip(ARMS, np.split(forward, len(ARMS), axis=1), strict=True):
        v = np.ascontiguousarray(w.T, dtype="<f2")
        if not np.isfinite(v).all() or not v.any():
            raise ValueError("Invalid factors")
        coef = v.astype("d").T
        result[k] = (
            v,
            {
                "error": float(
                    np.linalg.norm(x @ coef - targets[k]) / np.linalg.norm(targets[k])
                ),
                "guard": float(np.max(abs(g @ coef))),
            },
        )
    return result


def config():
    return {
        "program": checksum(Path(__file__)),
        "seed": SEED,
        "teacher": read(t.marker(t.FIT))["digest"],
        "basis": read(t.FRAME)["digest"],
        "student": read(SEEN)["digest"],
        "guard": read(study.marker(study.GUARD, "capture"))["digest"],
        "layer": LAYER,
        "rank": t.K,
        "ridge": p.RIDGE,
    }


def checked(file=DONE):
    data = study.load(file, config())
    files = data["files"]
    if (
        set(files) != set(ARMS)
        or len({v["sha256"] for v in files.values()}) != len(ARMS)
        or len({v["bytes"] for v in files.values()}) != 1
        or not all(
            0 <= data[k] <= 1.00001 for k in ("aligned", "score_share", "self_share")
        )
    ):
        raise ValueError("Changed rank or fit")
    for k, z in files.items():
        if (
            z["params"] != (net.DIM + net.WIDTHS[LAYER]) * t.K
            or checksum(path(k)) != z["sha256"]
            or z["bytes"] != path(k).stat().st_size
            or not 0 <= z["error"] < 10
            or not 0 <= z["guard"] < 1
        ):
            raise ValueError("Invalid compact adapter")
    return data


def fit():
    if DONE.exists():
        checked()
        return
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    cfg = config()
    captured()
    study.captured(study.GUARD)
    cases = t.panels()
    data = t.checked(t.config(cases), cases, t.FIT)
    b = t.frame()[2:]
    src = np.fromfile(t.marker(t.FIT).with_suffix(".bin"), dtype="<f4").reshape(
        2, p.N, t.s.D
    )
    teacher = t.joint(src.mean(axis=0, dtype="d")) @ b.T
    score = np.asarray([r[t.s.OPEN] for r in data["runs"]]).mean(axis=0)
    compact = np.memmap(TRACE, dtype="<f4", mode="r", shape=(p.N, net.stride(BASE)))
    branch = compact[:, LAYER * net.DIM : (LAYER + 1) * net.DIM].astype("d")
    begin = net.SPAN + sum(net.WIDTHS[:LAYER])
    x = compact[:, begin : begin + net.WIDTHS[LAYER]].astype("d")
    g = p.t.fit.feature(study.GUARD, LAYER)
    rotation, targets, report = align(
        teacher, t.joint(branch), t.joint(score[:, None])[:, 0]
    )
    files = {}
    gg = bit_tensors.library()
    key = f"blk.{LAYER}.ffn_down.weight.lora_"
    for k, (left, meta) in solve(x, g, targets).items():
        right = np.ascontiguousarray(rotation.T, dtype="<f2")
        save_adapter(gg, path(k), {key + "a": left, key + "b": right}, 2)
        files[k] = {
            **meta,
            "params": left.size + right.size,
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
        }
    study.save(DONE, cfg, {**report, "files": files}, checked)
    print("Aligned and verified", len(files), "rank", t.K, "adapters", flush=True)


def setup(k):
    path(k)
    files = checked()["files"]
    return {
        "program": checksum(Path(__file__)),
        "key": k,
        "fit": read(DONE)["digest"],
        "adapter": files[k]["sha256"] if k in ARMS else None,
        "deployment": net.config(BASE),
        "exe": checksum(net.n.EXE),
        "prompts": digest([q.prompt for group in t.panels().values() for q in group]),
    }


def verified(k, file=None):
    data = study.load(file or marker(k), setup(k))
    cases = t.panels()
    rows = data["rows"]
    source = read(SEEN)
    if (
        len(rows) != sum(map(len, cases.values()))
        or not 0 < data["seconds"] < 1e6
        or source["digest"] != digest(source["data"])
        or any(len(r) != len(p.net.a.IDS) for _, _, r in rows)
        or any(not all(map(math.isfinite, r)) for _, _, r in rows)
        or [r[0] for r in rows[: p.N]] != [z[0][0] for z in source["data"]["rows"]]
    ):
        raise ValueError("Invalid score rows")
    if k != BASE:
        prior = read(marker(BASE))
        if (
            digest(prior["data"]) != prior["digest"]
            or [r[0] for r in rows] != [r[0] for r in prior["data"]["rows"]]
            or k == RESET
            and rows != verified(BASE)["rows"]
        ):
            raise ValueError("Wrong lengths or failed student rollback")
    return data


def run(k):
    file = marker(k)
    if file.exists():
        verified(k)
        return
    cases = t.panels()
    rows = [q for group in cases.values() for q in group]
    cfg = setup(k)
    data = p.execute(rows, path(k), False, file)
    study.save(file, cfg, data, lambda tmp: verified(k, tmp))
    print("Verified", k, len(rows), "independent answers", flush=True)


def jobs():
    from campaign import Work

    run_prefix = p.net.n.job().command[:-1]
    yield Work(
        "interior-student-states",
        SEEN,
        (*run_prefix, "dense_interior_fit.py", "capture"),
        (study.marker(study.FIT, "map"), study.marker(study.GUARD, "capture"), t.DONE),
    )
    yield Work(
        "interior-align",
        DONE,
        ("./torch-run", "dense_interior_fit.py", "fit"),
        (SEEN, t.DONE),
    )
    prev = DONE
    for key in ORDER:
        yield Work(
            "interior-score-" + key,
            marker(key),
            (*run_prefix, "dense_interior_fit.py", key),
            (prev,),
        )
        prev = marker(key)


if __name__ == "__main__":
    operation = sys.argv[1]
    if operation == "capture":
        capture()
    elif operation == "fit":
        fit()
    else:
        run(operation)
