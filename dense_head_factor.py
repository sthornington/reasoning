"""Reassemble compact attention layers by measured effects on final predictions."""

import math
import mmap
import random
import shutil
import sys
import tempfile
from pathlib import Path
from statistics import fmean
from time import monotonic

import dense_head_probe as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

h, s, out = t.h, t.s, t.out
ROOT = h.ROOT / "factor"
META, FIT, PLAN, HELD, RESULT = (
    ROOT / (n + ".json") for n in ("layout", "fit", "assembly", "held", "result")
)
N = 26
SEED = 4093231
LOCAL, OTHER = h.MERGE, h.RANDOM
PARENTS = {LOCAL: [-1] * N, OTHER: [1] * N}
PICK, REVERSE, ROTATE = NEW = ("assemble", "inverse", "rotate")
RESET = t.RESET
HISTORY, ANSWER = t.VIEWS
TRIAL = "fitting"
WIDTH = 3072 * 2048 // 256 * 144
BYTES = 4 * math.prod(t.earlier.COUNTS)


def design():
    rng = random.Random(SEED)
    codes = rng.sample(range(1, 32), N)
    signs = rng.choices([-1, 1], k=N)
    return [
        [
            phase * a * (-1) ** ((i & b).bit_count())
            for a, b in zip(signs, codes, strict=True)
        ]
        for i in range(32)
        for phase in (1, -1)
    ]


def calibration(ids):
    if len(ids) != 768:
        raise ValueError("Unexpected split")
    rng = random.Random(SEED + 1)
    a, b = [rng.sample(range(16), 8) for _ in range(2)]
    return [
        ids[j * 128 + i * 8 + k]
        for j in range(4)
        for i in (a if j < 3 else b)
        for k in range(8)
    ]


def effects(costs):
    if len(costs) != 64 or any(not math.isfinite(x) for x in costs):
        raise ValueError("Incomplete design")
    return [
        -sum(a * b for a, b in zip(col, costs, strict=True)) / 32
        for col in zip(*design(), strict=True)
    ]


def arrangements(benefit):
    if len(benefit) != N or not all(map(math.isfinite, benefit)):
        raise ValueError("Expected one effect per block")
    pick = [1 if v > 0 else -1 for v in benefit]
    return {PICK: pick, REVERSE: [-x for x in pick], ROTATE: pick[13:] + pick[:13]}


def strongest(benefit):
    return sorted(range(N), key=lambda i: (-abs(benefit[i]), i))[:4]


def switches(benefit):
    for i in strongest(benefit):
        for parent, original in PARENTS.items():
            row = original.copy()
            row[i] *= -1
            yield f"{parent}-{i}", parent, i, row


def config():
    return {
        "source": checksum(Path(__file__)),
        "pack": read(out.DONE)["digest"],
        "histories": digest(calibration(s.c.d.inputs())),
        "assignments": digest(design()),
        "files": s.files(s.WIDE)[1],
        "metrics": [checksum(Path(m.__file__)) for m in (t, t.earlier, t.d, out)],
    }


def layout(file=META):
    doc = s.c.load(file, config())
    counts = [0] * N
    prev = 0
    for start, end, i in doc["spans"]:
        if (
            not 0 <= i < N
            or not prev <= start < end <= doc["size"]
            or end - start != WIDTH
        ):
            raise ValueError("Bad attention boundary")
        counts[i] += 1
        prev = end
    if (
        counts != [2] * N
        or doc["size"] + out.REDUCTION != out.source()[0].stat().st_size
    ):
        raise ValueError("Incorrect export")
    return doc


def prepare():
    import bit_tensors

    if META.exists():
        return layout()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    out.checked()
    gg = bit_tensors.library()
    readers = [gg.GGUFReader(str(out.file(k))) for k in PARENTS]
    for r in readers:
        out.architecture(r, 16)
    a, b = readers
    spans = []
    for left, right in zip(a.tensors, b.tensors, strict=True):
        if (left.name, left.data_offset, left.n_bytes) != (
            right.name,
            right.data_offset,
            right.n_bytes,
        ):
            raise ValueError("Mismatched tensor locations")
        if left.name.split(".")[-2] in (out.Q, out.O):
            spans.append(
                [
                    int(left.data_offset),
                    int(left.data_offset + left.n_bytes),
                    int(left.name.split(".")[1]),
                ]
            )
    spans.sort()
    pos = 0
    size = out.file(LOCAL).stat().st_size
    for start, end, _ in [*spans, [size, size, None]]:
        if out.fingerprint(a.data[pos:start]) != out.fingerprint(b.data[pos:start]):
            raise ValueError("Difference outside attention")
        pos = end
    s.c.save(META, cfg, {"size": size, "spans": spans}, layout)
    print("Matched query and output tensors", len(spans), flush=True)


def mix(target, sources, spans, row):
    if len(row) != N or set(row) - {-1, 1}:
        raise ValueError("Bad assignment")
    for start, end, i in spans:
        target[start:end] = sources[row[i]][start:end]
    if any(target[a:b] != sources[row[i]][a:b] for a, b, i in spans):
        raise ValueError("Changed attention weights")


def logits(name, view):
    return ROOT / f"{name}-{view}.f32"


def model(name):
    if name not in NEW:
        raise ValueError("Not a mixture")
    return ROOT / (name + ".gguf")


def schedule(held):
    if held:
        v = plan()["benefit"]
        for key, _, _, mask in switches(v):
            yield key, mask, HISTORY
        for key, mask in arrangements(v).items():
            for view in t.VIEWS:
                yield key, mask, view
        yield RESET, PARENTS[LOCAL], HISTORY
    else:
        yield s.WIDE, None, TRIAL
        for key, mask in PARENTS.items():
            yield key, mask, TRIAL
        for j, mask in enumerate(design()):
            yield str(j), mask, TRIAL
        yield RESET, PARENTS[LOCAL], TRIAL


def signature(held):
    return {
        "manifest": read(META)["digest"],
        "runtime": s.runtime(),
        "native": s.built(),
        "fit": read(PLAN)["digest"] if held else None,
        "panels": digest(t.inputs()) if held else None,
        "order": digest(list(schedule(held))),
    }


def validate_records(doc, order, full, deep):
    if len(doc) > len(order) or (full and len(doc) != len(order)):
        raise ValueError("Incomplete sequence")
    compact = None
    for record, (name, mask, view) in zip(doc, order[: len(doc)], strict=True):
        dest = logits(name, view)
        if (
            record["case"] != [name, mask, view]
            or dest.stat().st_size != BYTES
            or not 0 < record["seconds"] < math.inf
            or (deep and checksum(dest) != record["logits"])
        ):
            raise ValueError("Different prediction record")
        if mask is not None:
            compact = compact or record["buffers"]
            if compact != record["buffers"]:
                raise ValueError("Different memory usage")
        if name in NEW and (
            model(name).stat().st_size != out.file(LOCAL).stat().st_size
            or (deep and checksum(model(name)) != record["weights"])
        ):
            raise ValueError("Edited file changed")
    if full:
        expected = (
            t.read(t.DONE)["data"][LOCAL][HISTORY]["logits"]
            if order[0][2] != TRIAL
            else doc[1]["logits"]
        )
        if doc[-1]["logits"] != expected:
            raise ValueError("Rollback changed predictions")
    return doc


def records(held, deep=False):
    layout()
    return validate_records(
        s.c.load(HELD if held else FIT, signature(held)),
        list(schedule(held)),
        True,
        deep,
    )


def measure(held):
    end = HELD if held else FIT
    if end.exists():
        return records(held, True)
    cfg = signature(held)
    pending = end.with_suffix(".progress")
    order = list(schedule(held))

    def check(file, full=False):
        return validate_records(s.c.load(file, cfg), order, full, False)

    doc = s.c.load(pending, cfg) if pending.exists() else []
    validate_records(doc, order, False, True)
    spans = layout()["spans"]
    files = out.checked()
    full, adapter = s.verify(s.WIDE)
    ids = t.inputs() if held else {TRIAL: calibration(s.c.d.inputs())}
    # Reuse one private file in RAM. Replace only complete query/output tensors.
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        scratch = Path(tmp) / "student.gguf"
        shutil.copyfile(out.file(LOCAL), scratch)
        with (
            scratch.open("r+b") as dest,
            out.file(LOCAL).open("rb") as a,
            out.file(OTHER).open("rb") as b,
            mmap.mmap(dest.fileno(), 0) as target,
            mmap.mmap(a.fileno(), 0, access=mmap.ACCESS_READ) as left,
            mmap.mmap(b.fileno(), 0, access=mmap.ACCESS_READ) as right,
        ):
            for name, mask, view in order[len(doc) :]:
                actual = full
                weights = None
                if mask is not None:
                    mix(target, {-1: left, 1: right}, spans, mask)
                    actual = scratch
                    if name in NEW:
                        actual = model(name)
                        if view == HISTORY:
                            temp = actual.with_suffix(".pending")
                            shutil.copyfile(scratch, temp)
                            temp.replace(actual)
                        weights = checksum(actual)
                        if weights != checksum(scratch):
                            raise ValueError("Saved assignment drift")
                    if (name in PARENTS or name == RESET) and (
                        checksum(scratch)
                        != files[LOCAL if name == RESET else name]["model"]
                    ):
                        raise ValueError("Parent weights differ")
                path = logits(name, view)
                start = monotonic()
                memory = s.call(
                    (actual, adapter),
                    ("measure", "-", path),
                    ids[view],
                    path.with_suffix(".log"),
                )
                doc.append(
                    {
                        "case": [name, mask, view],
                        "seconds": monotonic() - start,
                        "buffers": memory,
                        "logits": checksum(path),
                        "weights": weights,
                    }
                )
                s.c.save(pending, cfg, doc, check)
                print("Verified", name, view, len(doc), len(order), flush=True)
    if (
        out.checked() != files
        or s.verify(s.WIDE) != (full, adapter)
        or signature(held) != cfg
    ):
        raise ValueError("Base changed")
    validate_records(doc, order, True, True)
    pending.replace(end)


def combine(parts):
    a, b, c, d = map(sum, zip(*parts, strict=True))
    if c <= 0:
        raise ValueError("No reference change")
    return [a / (8 * len(parts)), b / c, d]


def average(rows):
    return [fmean(column) for column in list(zip(*rows, strict=True))[:2]]


def objective(score, scale):
    return fmean(a / b for a, b in zip(score, scale, strict=True))


def view_array(path):
    import numpy as np

    return np.memmap(path, dtype="<f4", mode="r", shape=t.earlier.COUNTS)


def fitting(reference, values):
    parts = [
        [
            t.earlier.accumulate(reference[i : i + 8], values[i : i + 8], start == 192)
            for i in range(start, start + 64, 8)
        ]
        for start in range(0, 256, 64)
    ]
    return [
        average([combine(block[lo:hi]) for block in parts])
        for lo, hi in ((0, 8), (0, 4), (4, 8))
    ]


def learn(rows):
    if set(rows) != {*PARENTS, *map(str, range(64))} or any(
        len(value) != 3
        or any(
            len(v) != 2 or not (0 <= v[0] <= 1 and 0 <= v[1] < math.inf) for v in value
        )
        for value in rows.values()
    ):
        raise ValueError("Missing fitting measurements")
    costs = []
    for i, scale in enumerate(rows[LOCAL]):
        if min(scale) <= 0:
            raise ValueError("Degenerate local error")
        costs.append([objective(rows[str(j)][i], scale) for j in range(64)])
    fit, left, right = map(effects, costs)
    return {"benefit": fit, "halves": [left, right], "scale": rows[LOCAL][0]}


def plan(file=PLAN):
    data = s.c.load(
        file, {"fit": read(FIT)["digest"], "driver": checksum(Path(__file__))}
    )
    if data != {"errors": data["errors"], **learn(data["errors"])}:
        raise ValueError("Different assembled weights")
    return data


def choose():
    if PLAN.exists():
        return plan()
    cfg = {"fit": read(FIT)["digest"], "driver": checksum(Path(__file__))}
    records(False, True)
    ref = view_array(logits(s.WIDE, TRIAL))
    rows = {}
    for name, _, _ in schedule(False):
        if name not in (s.WIDE, RESET):
            rows[name] = fitting(ref, view_array(logits(name, TRIAL)))
    res = learn(rows)
    s.c.save(PLAN, cfg, {"errors": rows, **res}, plan)
    print(
        "Registered blocks for single exchanges", strongest(res["benefit"]), flush=True
    )


def metric_keys():
    return [*t.earlier.STAGES, *t.d.PARTS]


def assessment():
    return {
        "held": read(HELD)["digest"],
        "plan": read(PLAN)["digest"],
        "driver": checksum(Path(__file__)),
        "reference": read(t.SCORE)["digest"],
    }


def checked(file=RESULT):
    doc = s.c.load(file, assessment())
    keys = {name for name, _, _ in schedule(True)} - {RESET}
    if set(doc) != keys:
        raise ValueError("Incomplete held comparison")
    for name, data in doc.items():
        sizes = dict(zip(t.earlier.STAGES, [64] * 4, strict=True))
        if name in NEW:
            sizes.update(zip(t.d.PARTS, t.d.SIZES, strict=True))
        if set(data) != set(sizes):
            raise ValueError("Wrong stages")
        for key, (x, y, n) in data.items():
            if (
                not 0 <= x <= 1
                or not 0 <= y < math.inf
                or type(n) != int
                or not 0 <= n <= sizes[key]
            ):
                raise ValueError("Invalid score")
    return doc


def score():
    if RESULT.exists():
        return checked()
    cfg = assessment()
    records(True, True)
    t.checked(deep=True)
    t.summaries()
    result = {}
    for name, _, view in schedule(True):
        if name == RESET:
            continue
        ref = view_array(t.path(s.WIDE, view))
        val = view_array(logits(name, view))
        if view == HISTORY:
            result[name] = dict(
                zip(t.earlier.STAGES, t.earlier.summarize(ref, val), strict=True)
            )
        else:
            result[name].update(t.d.responses(ref, val))
    if cfg != assessment():
        raise ValueError("Measurement drift")
    s.c.save(RESULT, cfg, result, checked)
    print("Verified contextual interventions", len(result), flush=True)


def jobs():
    from campaign import Work

    cpu = ("./torch-run", "dense_head_factor.py")
    native = (*s.c.d.job().command[:-2], "dense_head_factor.py")
    yield Work("head-factor-layout", META, (*cpu, "prepare"), (out.DONE, t.SCORE))
    yield Work("head-factor-fit", FIT, (*native, "fit"), (META, s.READY))
    yield Work("head-factor-choose", PLAN, (*cpu, "choose"), (FIT,))
    yield Work("head-factor-held", HELD, (*native, "held"), (PLAN, s.READY))
    yield Work("head-factor-score", RESULT, (*cpu, "score"), (HELD, t.SCORE))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {
            "prepare": prepare,
            "fit": lambda: measure(False),
            "choose": choose,
            "held": lambda: measure(True),
            "score": score,
        }[sys.argv[1]]()
