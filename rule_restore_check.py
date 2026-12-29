"""Independent replication of rule-specific residual response on previously collected panels."""

import math
import os
import subprocess
import sys

import rule_restore_pair as pair
import rule_span_read as readout
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

parts = pair.parts
fit = pair.fit
trace = pair.trace
r = trace.states.j.g.t.r
SIZES = {"Confirmation": 56, "Fourth": 55, "Fifth": 59, "Logic": 25, "Riddles": 25}
MODES = ("constant", "phase", *pair.MODES)
COUNT = 2 * sum(SIZES.values())


def root(k):
    return pair.root(k) / "replication"


def marker(k, score=False):
    return root(k) / ("scores.json" if score else "capture.json")


def job(k, score=False):
    from campaign import Work

    if score:
        return Work(
            "rule-restore-score-" + k,
            marker(k, True),
            ("./torch-run", "rule_restore_check.py", k, "score"),
            (marker(k),),
        )
    return Work(
        "rule-restore-check-" + k,
        marker(k),
        (*trace.job(k).command[:-2], "rule_restore_check.py", k),
        (
            pair.marker(k),
            readout.INPUT,
            *(r.PANELS[name].marker("teacher", 768) for name in list(SIZES)[:3]),
        ),
    )


def cases():
    rows = []
    ref = trace.material()

    def change(a, b):
        return [(x, y) for x, y in zip(a, b, strict=True) if x != y]

    train = [v for kind, part, v, *_ in ref if kind == "logic" and part == "fit"]
    signal = change(train[0], train[1])
    if len(signal) != 2 or any(
        change(a, b) != signal for a, b in zip(train[::2], train[1::2], strict=True)
    ):
        raise ValueError("Unexpected instruction change")
    for panel in list(SIZES)[:3]:
        bench = r.PANELS[panel]
        ids = r.transfer.reference(panel, bench, 768)
        if len(ids) != SIZES[panel] or panel in r.TRAIN:
            raise ValueError("Changed panel")
        examples = r.b.g.panel_prompts(bench)
        for i in sorted(ids):
            a, b = [examples[2 * i + j][1] for j in (0, 1)]
            if change(a, b) != signal:
                raise ValueError("Different rule switch")
            rows.extend((a, b))
    extra = readout.checked_inputs()[2::3]
    if len(extra) != 100 or any(
        a != d or b != c
        for (a, b, _), (c, d, _) in zip(extra[::2], extra[1::2], strict=True)
    ):
        raise ValueError("Different answer conditions")
    rows.extend(q for _, _, q in extra)
    used = {tuple(v[: len(v) - n + 1]) for _, _, v, _, n in ref}
    if (
        len(rows) != COUNT
        or len(set(map(tuple, rows))) != COUNT
        or used.intersection(map(tuple, rows))
    ):
        raise ValueError("Unmatched or reused prefix")
    return [("logic", "fit", v, [len(v) - 1], 1) for v in rows]


def sources():
    head, body, cpp = trace.states.sources()
    for old, new in (
        ("n<=88", f"n<={COUNT}"),
        ("argc==6", "argc==7"),
        (
            "Sites=drop ? 1 : 20;",
            'Sites=std::stoi(argv[6]); require(Sites==1 || Sites==2,"Bad sites");',
        ),
    ):
        if cpp.count(old) != 1:
            raise ValueError("Changed capture")
        cpp = cpp.replace(old, new)
    return head, body, cpp


def config(k, rows):
    return {
        "version": 1,
        "pair": digest(read(pair.marker(k))),
        "panels": SIZES,
        "cases": digest(rows),
        "trace": digest(sources()),
        "bounds": trace.control(k),
    }


def capture(k):
    folder = root(k)
    folder.mkdir(parents=True, exist_ok=True)
    rows = cases()
    cfg = config(k, rows)
    ctrl = cfg["bounds"]
    for name, source in zip(
        ("network_head.h", "network_body.h", "capture.cpp"), sources(), strict=True
    ):
        (folder / name).write_text(source)
    exe = folder / "capture"
    r.test.t.build(folder / "capture.cpp", exe)
    files = {}
    for field, model, sites in (("donor", trace.DONORS[k], 2), ("recipient", k, 1)):
        path = trace.trial.study(model).path(model)
        if checksum(path) != ctrl[field]:
            raise ValueError("Bad donor or student")
        out = folder / (field + ".bin")
        drop = len(ctrl["before" if sites == 2 else "after"])
        with out.with_suffix(".log").open("wb") as log:
            proc = subprocess.run(
                [exe, path, out, "gpu", str(drop), str(ctrl["layer"]), str(sites)],
                input=trace.states.j.g.payload(rows),
                stdout=subprocess.PIPE,
                stderr=log,
                check=True,
            )
        if (
            proc.stdout != b"FIT 1\n" * COUNT
            or out.stat().st_size != sites * COUNT * trace.STRIDE * 4
            or checksum(path) != ctrl[field]
        ):
            raise ValueError("Incomplete sample")
        files[field] = checksum(out)
    size = 4 * trace.STRIDE
    with (
        (folder / "donor.bin").open("rb") as d,
        (folder / "recipient.bin").open("rb") as s,
    ):
        for _ in rows:
            if d.read(size) != s.read(size):
                raise ValueError("Different feature or residual")
            d.seek(size, 1)
    if cfg != config(k, cases()):
        raise ValueError("Changed sample")
    write(marker(k), {"config": cfg, "files": files, "digest": digest(files)})
    print("Matched", k, COUNT, flush=True)


def contrast(y, p):
    import numpy as np

    if (
        y.shape != p.shape
        or len(y) < 2
        or not all(np.isfinite(v).all() for v in (y, p))
    ):
        raise ValueError("Invalid contrast")
    yc = y - y.mean(0)
    pc = p - p.mean(0)
    if np.linalg.norm(yc) == 0:
        raise ValueError("No conditional variation")
    return [
        float(np.linalg.norm(y - p) / np.linalg.norm(y)),
        float(np.linalg.norm(yc - pc) / np.linalg.norm(yc)),
        float(np.linalg.norm(yc) ** 2 / np.linalg.norm(y) ** 2),
    ]


def checked(k):
    doc = read(marker(k, True))
    data = doc["data"]
    ref = read(marker(k))
    if (
        ref["config"] != config(k, cases())
        or ref["digest"] != digest(ref["files"])
        or doc["capture"] != digest(ref)
        or doc["digest"] != digest(data)
        or set(data) != set(MODES)
    ):
        raise ValueError("Changed comparison")
    for m, rows in data.items():
        if set(rows) != set(SIZES):
            raise ValueError("Incomplete comparison")
        for panel, (error, centered, fraction) in rows.items():
            if (
                not 0 <= error < math.inf
                or not 0 <= centered < math.inf
                or not 0 < fraction <= 1.000001
                or (m == "constant" and abs(centered - 1) > 1e-8)
                or fraction != data["constant"][panel][2]
            ):
                raise ValueError("Invalid variation")
    return data


def score(k):
    os.environ["OPENBLAS_NUM_THREADS"] = "3"
    import numpy as np

    pair.checked(k + "-both")
    trace.checked(k, True)
    ref = read(marker(k))
    if ref["config"] != config(k, cases()) or ref["digest"] != digest(ref["files"]):
        raise ValueError("Changed sample")
    for field in ("donor", "recipient"):
        if checksum(root(k) / (field + ".bin")) != ref["files"][field]:
            raise ValueError("Changed activation")
    donor = np.fromfile(root(k) / "donor.bin", dtype="<f4").reshape(
        COUNT, 2, trace.STRIDE
    )
    x = donor[:, 0, : trace.WIDTH].astype(float)
    y = donor[:, 1, trace.WIDTH :].astype(float) - donor[:, 0, trace.WIDTH :]
    dy = y[1::2] - y[::2]
    dx = x[1::2] - x[::2]
    _, training, _, groups, _, _ = parts.inputs(k)
    indexes = [i for i, g in enumerate(groups) if g == ("logic", "opening")]
    common = pair.differences(training, indexes).mean(0)
    predictions = {"constant": np.broadcast_to(common, dy.shape)}
    gg = fit.chain.base.bit_tensors.library()
    for m in MODES[1:]:
        study = fit if m == "phase" else pair
        a, b = parts.factors(gg, study.path(k + "-" + m))
        predictions[m] = (dx @ a) @ b.T
    data = {}
    for m, v in predictions.items():
        data[m] = {}
        start = 0
        for name, n in SIZES.items():
            data[m][name] = contrast(dy[start : start + n], v[start : start + n])
            start += n
    write(
        marker(k, True), {"capture": digest(ref), "data": data, "digest": digest(data)}
    )
    print("Verified", k, checked(k)["both"])


if __name__ == "__main__":
    (score if sys.argv[2:] == ["score"] else capture)(sys.argv[1])
