"""Sort original and Early changes in their common four-dimensional output space."""

import math
from pathlib import Path

import dense_joint_bridge as j
import dense_quiet_capture as cap
from binding_portable import checksum
from width_study import read

c, d, p = j.c, j.d, j.p
WIDTHS = j.WIDTHS
WIDE, NARROW = WIDTHS
EARLY, RESTORE = j.EARLY, j.RESTORE
SOFT, HARD, HALF = SORT = ("soft", "hard", "half")
HOLD, START, BODY = PART = ("hold", "start", "body")
EDITS = (*PART, *SORT)
ARMS = (*EDITS, RESTORE)
ROOT = j.ROOT / "sorting"
DONE = ROOT / "identities.json"
SCRIPT = Path(__file__)
SITES = cap.f.SITES[:-1]
REG = 1e-7
N = 2
SPLIT = (slice(0, 384), slice(384, 512), slice(512, 704), slice(704, 768))


def key(w, m):
    if w not in WIDTHS or m not in (*ARMS, EARLY):
        raise ValueError("Wrong exchange")
    return w + "-" + m


def files(w, m):
    stem = key(w, m)
    model, adapter = p.paths(p.BASE) if w == WIDE else j.pack.paths(w)
    if m == EARLY:
        adapter = j.ROOT / (stem + ".gguf")
    elif m != RESTORE:
        adapter = ROOT / (stem + ".gguf")
    return model, adapter


def config():
    return {
        "source": checksum(SCRIPT),
        "parent": j.config(),
        "files": read(j.DONE)["digest"],
        "archive": [read(t)["digest"] for t in (cap.wide.SEEN, cap.wide.native.SEEN)],
        "order": checksum(Path(cap.f.s.__file__)),
        "history": checksum(Path(cap.__file__)),
    }


def checked(file=DONE, verify=False):
    data = c.load(file, config())
    originals = c.load(j.DONE, j.config())
    if set(data["files"]) != {key(w, m) for w in WIDTHS for m in (*ARMS, EARLY)} or [
        r["layer"] for r in data["sites"]
    ] != list(SITES):
        raise ValueError("Incomplete result")
    for w in WIDTHS:
        origin = originals[key(w, RESTORE)]
        if (
            len({data["files"][key(w, m)]["adapter"] for m in (*ARMS, EARLY)})
            != len(ARMS) + 1
        ):
            raise ValueError("Repeated weights")
        for m in (*ARMS, EARLY):
            record = data["files"][key(w, m)]
            model, path = files(w, m)
            if (
                record != {**origin, "adapter": record["adapter"]}
                or record["bytes"] != path.stat().st_size + model.stat().st_size
                or (m not in EDITS and record != originals[key(w, m)])
                or (verify and checksum(path) != record["adapter"])
            ):
                raise ValueError("Altered adapter or size")
        if verify and checksum(model) != origin["model"]:
            raise ValueError("Changed model")
    for row in data["sites"]:
        if set(row["errors"]) != set(SORT) or any(
            len(loss) != 4 or not all(math.isfinite(x) and x >= 0 for x in loss)
            for loss in row["errors"].values()
        ):
            raise ValueError("Invalid ratio")
    if set(data["positions"]) != set(PART) or any(
        len(z) != 6 or not all(math.isfinite(x) and x >= 0 for x in z)
        for z in data["positions"].values()
    ):
        raise ValueError("Invalid position totals")
    return data


def scores(features, rows):

    if features.shape[:2] != (6, 768) or rows.shape != (4, features.shape[-1]):
        raise ValueError("Unexpected activation")
    # Accumulate in double precision. Residuals on tool prompts can be small.
    return (features.reshape(-1, features.shape[2]) @ rows.T).reshape(6, 768, 4)


def second(z):
    import numpy as np

    if z.ndim != 3 or z.shape[0] != 6 or z.shape[2] != 4:
        raise ValueError("Incorrect representation")
    g = np.einsum("pni,pnj->pij", z, z)
    return (g[0] + g[1:].mean(0)) / (2 * z.shape[1])


def normalize(x):
    import numpy as np

    scale = np.trace(x)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Empty direction")
    return x / scale


def sort_maps(work, tools):
    import numpy as np

    A, B = normalize(work), normalize(tools)
    ev, V = np.linalg.eigh(A - B)
    I = np.eye(4)
    soft = np.linalg.solve(A + B + REG * I, A).T
    hard = V[:, 2:] @ V[:, 2:].T
    if not np.allclose(soft @ (A + B + REG * I), A, atol=1e-10) or not np.allclose(
        hard @ hard, hard
    ):
        raise ValueError("Failed factorization")
    return {SOFT: soft, HARD: hard, HALF: 0.5 * I}, float(ev[2:].sum())


def separate(delta, features):
    import numpy as np

    mean = features[1, :512].mean(axis=0, dtype=float)
    if not np.linalg.norm(mean) > 0:
        raise ValueError("Empty first position")
    unit = mean / np.linalg.norm(mean)
    first = np.outer(delta @ unit, unit)
    if not np.allclose((delta - first) @ unit, 0, atol=1e-10):
        raise ValueError("Failed orthogonal split")
    return {HOLD: np.zeros_like(delta), START: first, BODY: delta - first}


def analyze(layer, old, new, output, x):
    import numpy as np

    old = old.astype(float)
    delta = new.astype(float) - old
    _, R = np.linalg.qr(output.astype(float), mode="reduced")
    z = scores(x, R @ delta)
    moments = [second(z[:, rows]) for rows in SPLIT]
    transforms, total = sort_maps(*moments[:2])
    edits = {m: np.linalg.solve(R, T @ R) @ delta for m, T in transforms.items()}
    if layer == N:
        edits.update(separate(delta, x))
    rounded = {m: (old + v).astype("<f2") for m, v in edits.items()}
    losses = {}
    positions = {}
    for m, value in rounded.items():
        v = scores(x, R @ (value.astype(float) - old))
        if m in SORT:
            losses[m] = [
                float(
                    np.trace(second((v - z if k % 2 == 0 else v)[:, split]))
                    / np.trace(moments[k])
                )
                for k, split in enumerate(SPLIT)
            ]
        else:

            def energies(y):
                return (y[:, 512:] ** 2).sum(2).mean(1).tolist()

            positions[m] = energies(z if m == HOLD else v)
    if layer == N:
        reconstruct = rounded[START].astype(float) + rounded[BODY].astype(float) - old
        if np.max(np.abs(reconstruct - new)) > max(
            1e-7, 0.001 * float(np.max(np.abs(new)))
        ):
            raise ValueError("Rounded decomposition failed")
    return rounded, {"layer": layer, "separation": total, "errors": losses}, positions


def write(gg, base, dest, rows):
    original = base.read_bytes()
    changed = bytearray(original)
    ranges = {}
    for t in gg.GGUFReader(str(base)).tensors:
        if t.name not in rows:
            continue
        value = rows[t.name]
        if (
            t.data.shape != value.shape
            or t.data.dtype != value.dtype
            or t.n_bytes != value.nbytes
        ):
            raise ValueError("Shape changed")
        left = int(t.data_offset)
        right = left + value.nbytes
        ranges[t.name] = slice(left, right)
        changed[left:right] = value.tobytes()
    if set(ranges) != set(rows):
        raise ValueError("Missing weights")
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(changed)
    loaded = j.load(gg, tmp)
    restored = bytearray(tmp.read_bytes())
    for k, where in ranges.items():
        if loaded[k].tobytes() != rows[k].tobytes():
            raise ValueError("Changed input rows")
        restored[where] = original[where]
    if restored != original:
        raise ValueError("Unrelated change")
    if dest.exists() and tmp.read_bytes() != dest.read_bytes():
        raise ValueError("Different export")
    tmp.replace(dest)
    return checksum(dest)


def run():
    import numpy as np

    import bit_tensors

    if DONE.exists():
        return checked(verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    source = j.checked(verify=True)
    cap.wide.checked()
    cap.wide.native.checked()
    gg = bit_tensors.library()
    orig, early = (j.load(gg, files(WIDE, m)[1]) for m in (RESTORE, EARLY))
    paths = cap.data(cap.WIDE, cap.ON)
    if cap.adapter(cap.WIDE) != files(WIDE, RESTORE)[1] or {
        v[0] for v in c.d.inputs()
    } != {1}:
        raise ValueError("Wrong source")
    edits = {m: {} for m in EDITS}
    sites = []
    positions = {}
    for layer in SITES:
        l, r = cap.p.f.names(layer)
        if not np.array_equal(orig[r], early[r]):
            raise ValueError("Distinct output")
        x = cap.f.s.ordered(*paths, layer)
        matrices, detail, pos = analyze(layer, orig[l], early[l], orig[r], x)
        for m, v in matrices.items():
            edits[m][l] = v
        sites.append(detail)
        if pos:
            positions = pos
        print("Sorted", layer, round(detail["separation"], 5), flush=True)
    saved = {}
    for w in WIDTHS:
        for m in (RESTORE, EARLY):
            saved[key(w, m)] = source[key(w, m)]
        original = source[key(w, RESTORE)]
        for m, rows in edits.items():
            dest = files(w, m)[1]
            base = files(w, EARLY if m in PART else RESTORE)[1]
            sha = write(gg, base, dest, rows)
            saved[key(w, m)] = {**original, "adapter": sha}
            if w == NARROW:
                wide = j.load(gg, files(WIDE, m)[1])
                narrow = j.load(gg, dest)
                if any(
                    v.tobytes() != narrow[k].tobytes()
                    for k, v in wide.items()
                    if k.endswith(".lora_a")
                ):
                    raise ValueError("Changed transferred inputs")
    c.save(
        DONE,
        cfg,
        {"files": saved, "sites": sites, "positions": positions},
        lambda v: checked(v, True),
    )
    print("Verified all rank-four exchanges", flush=True)


def job():
    from campaign import Work

    return Work(
        "sort-early-adapter",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--sort-early"),
        (j.DONE, cap.wide.SEEN, cap.wide.native.SEEN),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
