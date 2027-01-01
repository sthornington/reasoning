"""Recover a requested answer alphabet without fitting any answer labels."""

import math
from pathlib import Path

import dense_three_boundary as boundary
import dense_three_finish_trial as trial
from binding_portable import checksum
from width_study import read

f, c, b, j = trial.f, trial.c, trial.b, trial.j
w = c.w
KEY = "keep7"
ROOT = f.ROOT / "format"
READY = ROOT / "fit.json"
SCRIPT = Path(__file__)
BASE, PLUS, MINUS, TWICE, RESET = "base", "fit", "reverse", "twice", "restore"
GAINS = {PLUS: 1, MINUS: -1, TWICE: 2}
ORDER = (BASE, *GAINS, RESET)
SHIFT = 4.0


def code_mask():
    import numpy as np

    codes = [q.code for name in c.tr.PANEL for q in c.tr.questions(name)]
    if sorted(codes) != sorted(["ab", "ba", "word"] * 352):
        raise ValueError("Unexpected training format")
    return np.array([v == "word" for v in codes] + [False] * (f.d.TOTAL - len(codes)))


def config():
    return {
        "driver": checksum(SCRIPT),
        "base": read(f.READY)["digest"],
        "capture": read(f.d.marker(KEY))["digest"],
        "writer": checksum(Path(w.pair.__file__)),
        "vocab": boundary.LABELS,
        "weights": f.deployment(KEY, f.TWICE)[1],
    }


def path(arm):
    if arm not in GAINS:
        raise ValueError("Unknown correction")
    return ROOT / (arm + ".lora.gguf")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    _, ref, files, _ = f.deployment(KEY, f.TWICE)
    refs = doc["files"]
    if (
        set(refs) != set(GAINS)
        or len({x["adapter"] for x in refs.values()} | {ref["adapter"]}) != 4
    ):
        raise ValueError("Incomplete comparison")
    for arm, r in refs.items():
        if (
            r != {**ref, "adapter": r["adapter"]}
            or path(arm).stat().st_size != files[1].stat().st_size
            or (verify and checksum(path(arm)) != r["adapter"])
        ):
            raise ValueError("Wrong file or budget")
    if len(doc["stats"]) != 3 or not all(math.isfinite(v) for v in doc["stats"]):
        raise ValueError("Missing fit data")
    return doc


def deployment(arm):
    if arm not in ORDER:
        raise ValueError("Unknown response edit")
    n, ref, files, v = f.deployment(KEY, f.TWICE)
    if arm in GAINS:
        ref = checked()["files"][arm]
        files = files[0], path(arm)
    return n, ref, files, v


def axis(head):
    import numpy as np

    target = np.array([1, 1, 0, 0, 0, 0, 0], dtype=float)
    out = np.linalg.pinv(head) @ target
    if not np.allclose(head @ out, target, atol=1.0e-8):
        raise ValueError("Cannot separate word from letter scores")
    return out


def fit():
    import numpy as np

    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    n, ref, files, _ = deployment(BASE)
    verify = c.tr.r.t.a.verify
    verify(ref, files)
    words = code_mask()
    x = f.data(KEY)[0]
    coef = f.solve(
        np.vstack([x[~words], x[words]]),
        np.full(words.sum(), SHIFT),
        int((~words).sum()),
    )
    gg = bit_tensors.library()
    tensors = {t.name: t for t in gg.GGUFReader(str(files[0])).tensors}
    emb = tensors["token_embd.weight"]
    ids = [boundary.LABELS[v] for v in ("YES", "NO", "A", "B")] + [19267, 1488, 2]
    rows = emb.data.reshape(131072, -1)[ids]
    head = gg.quants.dequantize(rows, emb.tensor_type).reshape(7, w.W).astype(float)
    head *= tensors["output_norm.weight"].data.ravel().astype(float)
    out = axis(head)
    source = gg.GGUFReader(str(files[1]))
    old = {t.name: t.data.copy() for t in source.tensors}
    a, bname = [f"blk.{25 - n}.ffn_down.weight" + s for s in (w.A, w.B)]
    if (
        source.fields["adapter.lora.alpha"].contents() != 2
        or old[a].shape != (16, f.d.FEATURES)
        or old[a][13:].any()
        or old[bname][:, 13:].any()
    ):
        raise ValueError("No free direction")
    scale = np.sqrt(8 * np.max(np.abs(out)) / np.max(np.abs(coef)))
    records = {}
    stats = []
    for arm, gain in GAINS.items():
        z = {**old, a: old[a].copy(), bname: old[bname].copy()}
        z[a][13] = coef * scale
        z[bname][:, 13] = 8 * gain * out / scale
        dest = path(arm)
        w.pair.write(gg, dest, z)
        orig = {t.name: t.data for t in gg.GGUFReader(str(dest)).tensors}
        if set(orig) != set(z) or any(
            not np.array_equal(orig[k], val) for k, val in z.items()
        ):
            raise ValueError("Adapter mismatch")
        effect = (
            np.outer(
                x @ orig[a][13].astype(float), head @ orig[bname][:, 13].astype(float)
            )
            / 8
        )
        if (
            not np.isfinite(effect).all()
            or np.max(np.abs(effect[~words])) > 0.04
            or np.max(np.abs(effect[:, 2:])) > 0.04
        ):
            raise ValueError("Drift after rounding")
        if arm == PLUS:
            stats = [
                float(np.mean(effect[words, :2])),
                float(np.max(np.abs(effect[~words]))),
                float(np.max(np.abs(effect[:, 0] - effect[:, 1]))),
            ]
        records[arm] = {**ref, "adapter": checksum(dest)}
    verify(ref, files)
    j.c.save(
        READY, cfg, {"files": records, "stats": stats}, lambda file: checked(file, True)
    )
    print("Verified word lift", stats, flush=True)


def job():
    from campaign import Work

    return Work(
        "three-format-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-format"),
        (f.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
