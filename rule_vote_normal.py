"""Exchange a readable comparison component while retaining the original output path."""

import math
import os
import random
import subprocess

import rule_vote_head as h
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d = h.d
v, pos, f = d.v, d.pos, d.f
ROOT = h.ROOT / "exchange"
DONE = ROOT / "results.json"
SRC = ROOT / "normal.cpp"
EXE = ROOT / "normal"
STAGES = ("full", "normal", "complement", "random")


def donor(i):
    return i + (8, 4, -8)[i % 12 // 4]


def unit(xs):
    norm = math.sqrt(sum(a * a for a in xs))
    if not norm > 0:
        raise ValueError("Empty direction")
    return [x / norm for x in xs]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def axes(weights):
    rng = random.Random(317009)
    w = unit(weights)
    r = [rng.gauss(0, 1) for _ in w]
    p = dot(w, r)
    return w, unit([x - p * y for x, y in zip(r, w, strict=True)])


def split(a, b, axis, noise):
    p = dot(b, axis) - dot(a, axis)
    return (
        b,
        [x + p * y for x, y in zip(a, axis, strict=True)],
        [x - p * y for x, y in zip(b, axis, strict=True)],
        [x + p * y for x, y in zip(a, noise, strict=True)],
    )


def source():
    s = pos.source()
    if s.count("l_out-23") != 1:
        raise ValueError("Unexpected runtime")
    return s.replace("l_out-23", "l_out-14")


def cfg():
    if source() != SRC.read_text():
        raise ValueError("Different exchange runtime")
    return {
        "training": h.setup(),
        "src": checksum(SRC),
        "exe": checksum(EXE),
        "inputs": digest(d.pos.inputs()),
        "captures": read(d.marker("low"))["hashes"],
        "model": d.setup("low")["model"],
        "adapter": d.setup("low")["adapter"],
        "seed": 317009,
        "donors": [donor(i) for i in range(pos.N)],
    }


def reference(stream, i):
    stream.seek(i * d.tr.STRIDE + 29 * f.VECTOR.size)
    x = stream.read(f.VECTOR.size)
    stream.seek((i + 1) * d.tr.STRIDE - f.CAPTURE.size)
    return x + stream.read(f.CAPTURE.size)


def intervention():
    from contextlib import ExitStack

    weights = f.VECTOR.unpack((h.ROOT / "middle.bin").read_bytes()[:-4])
    axis, noise = axes(weights)
    with ExitStack() as stack:
        files = [stack.enter_context((ROOT / (s + ".set")).open("wb")) for s in STAGES]
        with d.trace("low").open("rb") as stream:
            for i in range(pos.N):
                a, b = [
                    f.VECTOR.unpack(reference(stream, k)[: f.VECTOR.size])
                    for k in (i, donor(i))
                ]
                for path, x in zip(files, split(a, b, axis, noise), strict=True):
                    path.write(f.VECTOR.pack(*x))
                    path.write(bytes(f.CAPTURE.size))


def verify_normal():
    import struct

    coeff = struct.unpack("<3073f", (h.ROOT / "middle.bin").read_bytes())
    choices = read(h.READY)["heads"]["middle"]
    changed = 0
    with (ROOT / "normal.set").open("rb") as stream:
        for i, original in enumerate(choices):
            x = f.VECTOR.unpack(stream.read(f.VECTOR.size))
            if len(stream.read(f.CAPTURE.size)) != f.CAPTURE.size:
                raise ValueError("Truncated replacement")
            decision = v.YES if dot(x, coeff[:-1]) + coeff[-1] > 0 else v.NO
            if decision != choices[donor(i)]:
                raise ValueError("Readout failed to transfer")
            changed += decision != original and i % 12 // 4 != 1
        if stream.read(1) or len(choices) != pos.N:
            raise ValueError("Wrong intervention count")
    return changed


def replay():
    verify_normal()
    with d.trace("low").open("rb") as stream:
        original = [reference(stream, i) for i in range(pos.N)]
    results = {}
    for stage in STAGES:
        changes = []
        with (ROOT / (stage + ".bin")).open("rb") as raw:
            for i, j in pos.order("last"):
                record = raw.read(pos.STRIDE)
                if record[: f.VECTOR.size] != original[i][: f.VECTOR.size]:
                    raise ValueError("Different recipient")
                if j < 0:
                    if record != original[i]:
                        raise ValueError("Failed identity or restoration")
                    continue
                if j != i or i != len(changes):
                    raise ValueError("Unexpected donor index")
                logits = f.CAPTURE.unpack(record[f.VECTOR.size :])[-4:]
                changes.append([f.winner(logits), f.margin(logits)])
            if raw.read(1) or len(changes) != pos.N:
                raise ValueError("Wrong response count")
        results[stage] = changes
    return results


def checked(file=None):
    doc = read(file or DONE)
    if (
        doc["config"] != cfg()
        or doc["digest"] != digest(doc["data"])
        or doc["data"] != replay()
    ):
        raise ValueError("Exchange mismatch")
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "vote-normal-exchange",
        DONE,
        (*pos.job().command[:-1], "rule_vote_normal.py"),
        (h.marker("third"), d.DONE),
    )


def run():
    h.checked("third")
    d.checked_capture("low")
    ROOT.mkdir(exist_ok=True, parents=True)
    SRC.write_text(source())
    v.runner.BUILD.build(SRC, EXE)
    config = cfg()

    def verify():
        if (
            checksum(v.BASE) != config["model"]
            or checksum(v.ADAPTER) != config["adapter"]
        ):
            raise ValueError("Model drift")

    verify()
    intervention()
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    plan = pos.order("last")
    pairs = pos.inputs()
    lines = [str(len(plan))]
    for i, j in plan:
        x = pairs[i][0]
        lines.append(" ".join(map(str, [len(x), *x, j])))
    for stage in STAGES:
        logfile = ROOT / (stage + ".log")
        with logfile.open("wb") as log:
            subprocess.run(
                [
                    EXE,
                    v.BASE,
                    v.ADAPTER,
                    ROOT / (stage + ".bin"),
                    str(v.THREADS),
                    ROOT / (stage + ".set"),
                ],
                text=True,
                input="\n".join(lines) + "\n",
                env=env,
                stderr=log,
                check=True,
            )
        if b"offloaded 27/27 layers to GPU" not in logfile.read_bytes():
            raise ValueError("Incomplete GPU load")
    verify()
    results = replay()
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": config, "data": results, "digest": digest(results)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified interventions", len(results) * pos.N, flush=True)


def comparisons(labels, base, changed):
    if len(labels) != pos.N or len(base) != pos.N or len(changed) != pos.N:
        raise ValueError("Incomplete intervention")
    out = []
    for same in (False, True):
        indices = [i for i, y in enumerate(labels) if (y == labels[donor(i)]) == same]
        if len(indices) != (288 if same else 576):
            raise ValueError("Wrong donor class")
        old = {i for i in indices if base[i][0] == labels[i]}
        new = {i for i in indices if changed[i][0] == labels[i]}
        donor_right = sum(changed[i][0] == labels[donor(i)] for i in indices)
        movement = [
            (changed[i][1] - base[i][1]) * (1 if labels[donor(i)] == v.YES else -1)
            for i in indices
        ]
        out.append(
            [
                "same" if same else "opposite",
                len(indices),
                len(old),
                len(new),
                len(new - old),
                len(old - new),
                donor_right,
                sum(base[i][0] != changed[i][0] for i in indices),
                sum(movement) / len(indices),
            ]
        )
    return out


def report():
    from followups import row

    if not DONE.is_file():
        return []
    data = checked()
    with d.trace("low").open("rb") as stream:
        scores = [
            f.CAPTURE.unpack(reference(stream, i)[f.VECTOR.size :])[-4:]
            for i in range(pos.N)
        ]
    base = [[f.winner(x), f.margin(x)] for x in scores]
    if [w for w, m in base] != d.checked()["low"]["answer"]:
        raise ValueError("Wrong baseline")
    labels = [y for x, y in pos.inputs()]
    rows = []
    for name, changes in data.items():
        for *counts, movement in comparisons(labels, base, changes):
            rows.append(row(name, *counts, f"{movement:.4f}"))
    return [
        "### Does the student rely on the readable component?",
        "",
        "At layer 14, change only the last prompt state and retain the model’s own output path. Full replaces the state with the matched donor. Normal exchanges only the component along the classifier weights. Complement exchanges everything perpendicular to those weights. Random changes an orthogonal direction by the same length as Normal. All 192 identity and restoration checks matched exactly.",
        "",
        "Opposite exchanges the two readings one tenth either side of the limit. Same changes an equality reading to one tenth above. Station, subject and wording remain fixed. Recipient counts use the original question. Donor counts use the verdict on the substituted measurement. Shift is the average change in the donor answer’s score relative to the other binary answer, in logit units. These diagnostic changes test first choices only.",
        "",
        "| Change | Donor | Questions | Prior | Recipient | Gained | Lost | Donor verdict | Changed | Shift |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run()
