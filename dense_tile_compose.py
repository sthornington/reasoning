"""Choose each native branch on the same Local state and export static deployments."""

import math
import os
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

import dense_tile_calibrate as cal
from binding_portable import checksum
from width_study import read

c, b, i = cal.c, cal.b, cal.i
ROOT = cal.ROOT / "assembly"
DONE = ROOT / "selection.json"
CORRECT, BRANCH, ROTATE = ORDER = ("correct", "branch", "rotate")


def path(k):
    if k not in ORDER:
        raise ValueError("Unknown assembly")
    return ROOT / (k + ".gguf")


def config():
    return {
        "code": checksum(Path(__file__)),
        "sources": read(b.DONE)["digest"],
        "criterion": checksum(Path(b.f.__file__)),
        "calibration": {k: read(cal.marker(k))["digest"] for k in cal.ORDER},
    }


def scores(wide, actual):
    import numpy as np

    if wide.shape != actual.shape or wide.shape != (512, 2, 3072):
        raise ValueError("Unexpected calibration site")
    target = wide[:, 1] - wide[:, 0]
    error = actual[:, 1] - wide[:, 1]
    incoming = actual[:, 0] - wide[:, 0]
    if not np.isfinite(incoming).all():
        raise ValueError("Nonfinite residual")
    return [*b.f.losses(target, error), *b.f.losses(target, error - incoming)]


def choose(rows):
    if len(rows) != 26 or any(
        set(layer) != set(i.SMALL)
        or any(
            len(z) != 4 or any(not 0 <= v < math.inf for v in z) for z in layer.values()
        )
        for layer in rows
    ):
        raise ValueError("Wrong branch scores")

    def pick(start):
        return [
            min(i.SMALL, key=lambda k: mean(layer[k][start : start + 2]))
            for layer in rows
        ]

    best = pick(0)
    return {CORRECT: best, BRANCH: pick(2), ROTATE: best[13:] + best[:13]}


def measure():
    import numpy as np

    states = {}
    for key in cal.ORDER:
        cal.checked(key)
        raw = np.memmap(
            cal.marker(key).with_suffix(".bin"),
            mode="r",
            dtype="f",
            shape=(512, i.STRIDE // 4),
        )
        states[key] = raw[:, : 52 * 3072].reshape(512, 26, 2, 3072)
    rows = []
    for j in range(26):
        wide = states[cal.d.WIDE][:, j].astype("d")
        layer = {}
        for k in i.SMALL:
            x = states[k][:, j].astype("d")
            if not np.array_equal(x[:, 0], states[b.BASE][:, j, 0]):
                raise ValueError("Underlying input changed")
            layer[k] = scores(wide, x)
        rows.append(layer)
    return rows


def verified(file=DONE, deep=False):
    doc = c.load(file, config())
    choices = choose(doc["rows"])
    if choices != doc["choices"] or set(doc["models"]) != set(ORDER):
        raise ValueError("Changed branch selections")
    known = b.files()["models"]
    layouts = {v: [k] * 26 for k, v in known.items()}
    for k in ORDER:
        sha = doc["models"][k]
        if (
            layouts.setdefault(sha, choices[k]) != choices[k]
            or path(k).stat().st_size != b.p.SIZE
            or (deep and checksum(path(k)) != sha)
        ):
            raise ValueError("Invalid model or duplicate")
    if len(layouts) != len({tuple(layout) for layout in layouts.values()}):
        raise ValueError("Same choices yielded different files")
    return doc


def parts():
    import bit_tensors

    gg = bit_tensors.library()
    table = None
    for k in i.SMALL:
        view = b.reader(gg, b.path(k))
        current = sorted(
            (int(t.data_offset), int(t.n_bytes), t.name)
            for t in view.tensors
            if t.name in b.TARGETS
        )
        if table is not None and table != current:
            raise ValueError("Files have different layouts")
        table = current
        del view
    if len(table) != 78 or {x[2] for x in table} != set(b.TARGETS):
        raise ValueError("Incomplete branch table")
    return table


def segments(table, assignments):
    cursor = 0
    for start, n, name in table:
        if (
            cursor > start
            or n != b.f.HIDDEN * b.f.WIDTH // 256 * b.f.PACKED
            or start + n > b.p.SIZE
        ):
            raise ValueError("Invalid branch range")
        if start > cursor:
            yield cursor, start - cursor, b.BASE
        yield start, n, assignments[b.TARGETS[name][0]]
        cursor = start + n
    if cursor < b.p.SIZE:
        yield cursor, b.p.SIZE - cursor, b.BASE


def export(dest, table, assignments, base_hash):
    from hashlib import sha256

    restore = sha256()
    with ExitStack() as stack:
        streams = {k: stack.enter_context(b.path(k).open("rb")) for k in i.SMALL}
        with dest.open("wb") as out:
            for pos, n, k in segments(table, assignments):
                streams[k].seek(pos)
                if out.tell() != pos:
                    raise ValueError("Unexpected offset")
                while n:
                    data = streams[k].read(min(1 << 20, n))
                    if not data or out.write(data) != len(data):
                        raise ValueError("Failed assembly")
                    n -= len(data)
            out.flush()
            os.fsync(out.fileno())
        with dest.open("rb") as f:
            for pos, n, k in segments(table, assignments):
                streams[k].seek(pos)
                streams[b.BASE].seek(pos)
                while n:
                    x = f.read(min(1 << 20, n))
                    if not x or x != streams[k].read(len(x)):
                        raise ValueError("Weights changed")
                    restore.update(x if k == b.BASE else streams[b.BASE].read(len(x)))
                    n -= len(x)
            if f.read(1) or restore.hexdigest() != base_hash:
                raise ValueError("Rollback failed")
    return checksum(dest)


def build():
    if DONE.exists():
        return verified(deep=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    known = b.files(verify=True)["models"]
    rows = measure()
    result = choose(rows)
    table = parts()
    by_layout = {tuple([k] * 26): b.path(k) for k in i.SMALL}
    models = {}
    for k, choices in result.items():
        old = by_layout.get(tuple(choices))
        dest = path(k)
        if old:
            if not dest.exists():
                os.link(old, dest)
            if checksum(dest) != checksum(old):
                raise ValueError("Duplicate mismatch")
            sha = checksum(old)
        else:
            tmp = dest.with_suffix(".pending")
            sha = export(tmp, table, choices, known[b.BASE])
            if dest.exists() and sha != checksum(dest):
                raise ValueError("Changed assembly")
            tmp.replace(dest)
        by_layout[tuple(choices)] = dest
        models[k] = sha
        print(k, choices, flush=True)
    if cfg != config() or b.files(verify=True)["models"] != known:
        raise ValueError("Source changed")
    c.save(
        DONE,
        cfg,
        {"rows": rows, "choices": result, "models": models},
        lambda p: verified(p, True),
    )


def job():
    from campaign import Work

    return Work(
        "tiles-assembly",
        DONE,
        ("./torch-run", "dense_tile_compose.py"),
        tuple(cal.marker(k) for k in cal.ORDER),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
