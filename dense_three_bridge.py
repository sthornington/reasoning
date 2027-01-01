"""One-model greedy decoding with a fixed scalar residual connection."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_confirm as confirm
from binding_portable import checksum
from skills_probe import digest
from width_study import read

a = confirm.gain
g, d, j = a.g, a.d, a.j
w, t = g.w, confirm.t
SCRIPT = Path(__file__)
CPP = SCRIPT.with_suffix(".cpp")
ROOT = a.ROOT / "bridge"
EXE = ROOT / "predict"
BUILD, READY = ROOT / "build.json", ROOT / "files.json"
PAD, MID, MAIN, NEG, HIGH, LOW, RESET = (
    "pad",
    "middle",
    "plus16",
    "minus16",
    "plus64",
    "minus64",
    "restore",
)
SCALES = {PAD: 0, MID: 0, MAIN: 16, NEG: -16, HIGH: 64, LOW: -64, RESET: 0}
DEV, FRESH = "development", "new"
HEADER = struct.Struct("<2i")
STATS = struct.Struct("<2d")
VECTOR = struct.Struct("<4i2816f")


def names(panel):
    if panel not in (DEV, FRESH):
        raise ValueError("Unknown bridge study")
    return tuple(SCALES) if panel == DEV else (PAD, MID, MAIN, NEG, RESET)


def marker(panel, name):
    if name not in names(panel):
        raise ValueError("Unknown comparison")
    return ROOT / panel / (name + ".json")


def build_config():
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(CPP),
        "engine": d.source.native.checked(),
    }


def built(file=BUILD):
    saved = j.c.load(file, build_config())
    if saved != checksum(EXE):
        raise ValueError("Changed inference runner")
    return saved


def build():
    if BUILD.is_file():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    d.source.f.d.h.stage().z.RUNNER.build(CPP, EXE)
    j.c.save(BUILD, build_config(), checksum(EXE), built)


def adapter(name):
    if name not in SCALES:
        raise ValueError("Unknown adapter")
    return (
        g.deployment(g.ORIGINAL) if name in (PAD, RESET) else a.deployment("midpoint")
    )


def vector(name):
    return ROOT / ("weight-" + str(SCALES[name]) + ".bin")


def spec():
    return {
        "driver": checksum(SCRIPT),
        "inputs": read(g.READY)["digest"],
        "comparison": read(a.READY)["digest"],
        "kernel": built(),
    }


def checked_files(file=READY):
    doc = j.c.load(file, spec())
    ref = adapter(MID)[1]
    if (
        set(doc["vectors"]) != set(SCALES)
        or doc["parameters"] != ref["parameters"] + w.W
        or doc["bytes"] != ref["bytes"] + VECTOR.size
    ):
        raise ValueError("Different bridge size")
    zero = VECTOR.unpack(vector(MID).read_bytes())
    if (
        not 0 <= doc["relative"] < 0.005
        or list(zero[:4]) != doc["channels"]
        or any(zero[4:])
    ):
        raise ValueError("Bad zero control")
    base = VECTOR.unpack(vector(MAIN).read_bytes())
    if not all(math.isfinite(x) for x in base) or not any(base[4:]):
        raise ValueError("Nonfinite or missing direction")
    for name, scale in SCALES.items():
        values = VECTOR.unpack(vector(name).read_bytes())
        if (
            doc["vectors"][name] != checksum(vector(name))
            or values[:4] != zero[:4]
            or any(
                x != y * scale / 16 for x, y in zip(values[4:], base[4:], strict=True)
            )
        ):
            raise ValueError("Changed projection")
    return doc


def compress(plus, minus):
    import numpy as np

    if plus.shape != minus.shape or plus.ndim != 2 or plus.shape[1] != 4:
        raise ValueError("Expected four columns")
    directions = (plus.astype(float) - minus.astype(float)) / 8
    signs = np.array([1.0, 1.0, -1.0, -1.0])
    mean = (directions @ signs) / 4
    if not np.isfinite(mean).all() or not np.linalg.norm(mean) > 0:
        raise ValueError("Invalid signal direction")
    err = np.linalg.norm(directions - np.outer(mean, signs)) / np.linalg.norm(
        directions
    )
    if not 0 <= err < 0.005:
        raise ValueError("Inconsistent signed directions")
    return mean, float(err)


def export():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked_files()
    cfg = spec()
    g.checked(verify=True)
    a.checked(verify=True)
    indices = w.checked()["picked"]
    gg = bit_tensors.library()

    def columns(key):
        rd = gg.GGUFReader(str(g.path(key)))
        mats = {v.name: v.data for v in rd.tensors}
        inp = mats[w.D + w.A][4:]
        if (
            not np.array_equal(inp[:, indices], np.eye(4))
            or np.count_nonzero(inp) != 4
            or rd.fields["adapter.lora.alpha"].contents() != 2
        ):
            raise ValueError("Unexpected down-projection layout")
        return mats[a.KEY][:, 4:].copy()

    mean, error = compress(columns(g.RAW), columns(g.FLIP))
    ref = adapter(MID)[1]
    doc = {
        "channels": indices,
        "relative": error,
        "vectors": {},
        "parameters": ref["parameters"] + w.W,
        "bytes": ref["bytes"] + VECTOR.size,
    }
    for name, k in SCALES.items():
        path = vector(name)
        path.write_bytes(VECTOR.pack(*indices, *(mean * k)))
        doc["vectors"][name] = checksum(path)
    j.c.save(READY, cfg, doc, checked_files)
    print(
        "Verified one-vector export", doc["parameters"], doc["bytes"], error, flush=True
    )


@cache
def inputs(panel):
    if panel == DEV:
        groups = list(g.w.r.inputs().values())
    elif panel == FRESH:
        groups = [confirm.study().student().checked(t.REF, t.DIRECT)["ids"][t.s.TEST]]
    else:
        raise ValueError("Unknown panel")
    rows = [r for group in groups for r in group]
    if (
        len(rows) != (768 if panel == DEV else 384)
        or len({tuple(v) for v in rows}) != len(rows)
        or any(not 4 < len(v) < 488 or v[:2] != [1, 17] for v in rows)
    ):
        raise ValueError("Incorrect tokenization")
    return rows


def config(panel, name):
    marker(panel, name)
    return {
        "spec": spec(),
        "vector": checked_files()["vectors"][name],
        "panel": panel,
        "name": name,
        "prompts": digest(inputs(panel)),
        "weights": adapter(name)[1],
    }


def parse(blob, n):
    repeat = d.source.repeats(n)
    offset = 0
    records = []
    for _ in range(n + len(repeat)):
        size, nbytes = HEADER.unpack_from(blob, offset)
        if not 0 < size <= 24 or not 0 <= nbytes <= 8192:
            raise ValueError("Bad reply length")
        offset += HEADER.size
        tok = struct.unpack_from(f"<{size}i", blob, offset)
        offset += size * 4
        if (
            any(not 0 <= x < 131072 for x in tok)
            or 2 in tok[:-1]
            or (size < 24 and tok[-1] != 2)
        ):
            raise ValueError("Bad token history")
        text = blob[offset : offset + nbytes].decode("utf-8", errors="replace")
        offset += nbytes
        records.append((tok, text))
    seconds, kib = STATS.unpack(blob[offset:])
    if not 0 < seconds < 7200 or not 1 < kib < 128 * 2**20:
        raise ValueError("Bad runtime measurement")
    if records[n:] != [records[i] for i in repeat]:
        raise ValueError("Independent repeat changed")
    return records[:n], seconds, kib / 1024


def checked(panel, name, file=None):
    dest = marker(panel, name)
    doc = j.c.load(file or dest, config(panel, name))
    raw = dest.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed run")
    records, seconds, rss = parse(raw.read_bytes(), len(inputs(panel)))
    if name == RESET and records != checked(panel, PAD)[0]:
        raise ValueError("Rollback changed replies")
    return records, seconds, rss


def run(panel, name):
    dest = marker(panel, name)
    if dest.exists():
        return checked(panel, name)
    dest.parent.mkdir(exist_ok=True, parents=True)
    cfg = config(panel, name)
    size, ref, paths = adapter(name)
    verify = g.tr.r.t.a.verify
    verify(ref, paths)
    seq = inputs(panel)
    raw, seconds = d.source.f.v.c.base.native.execute(
        size,
        paths,
        seq + [seq[i] for i in d.source.repeats(len(seq))],
        EXE,
        dest,
        extra=(vector(name),),
    )
    verify(ref, paths)
    doc = {"sha": checksum(raw), "seconds": seconds}
    raw.replace(dest.with_suffix(".bin"))
    j.c.save(dest, cfg, doc, lambda file: checked(panel, name, file))
    print(
        "Verified autonomous bridge",
        panel,
        name,
        len(seq),
        round(seconds, 1),
        flush=True,
    )


def jobs(panel):
    from campaign import Work

    deps = [BUILD, READY]
    if panel == DEV:
        yield Work(
            "three-bridge-build",
            BUILD,
            (
                "flock",
                ".local/budget-export.lock",
                "python3",
                "-B",
                SCRIPT.name,
                "build",
            ),
            (d.source.native.BUILD,),
        )
        yield Work(
            "three-bridge-export",
            READY,
            ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-bridge"),
            (BUILD, g.READY, a.READY),
        )
    else:
        deps.extend(
            [
                marker(DEV, RESET),
                confirm.SEAL,
                confirm.study().student().marker(t.REF, t.DIRECT),
            ]
        )
    for name in names(panel):
        path = marker(panel, name)
        yield Work(
            "three-bridge-" + panel + "-" + name,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, panel, name),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            export()
        elif sys.argv[1] == "build":
            build()
        else:
            run(*sys.argv[1:])
