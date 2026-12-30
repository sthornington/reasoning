"""Fit final RMS weights on Select only. Verify the exported files and CPU readout.

With the pinned student and per-layer CPU runtime installed, use the offline
tokenizer environment for rule_verdict_cpu.py and the search prepare step.
Keep the same private result directory mounted for those steps. On the host
hide accelerators and run the measurement with low scheduling priority.

    python3 rule_verdict_cpu.py
    CUDA_VISIBLE_DEVICES='' nice -n 12 python3 rule_verdict_fit.py measure
    python3 rule_verdict_search.py material
    python3 rule_verdict_search.py prepare
    CUDA_VISIBLE_DEVICES='' nice -n 12 python3 rule_verdict_search.py measure

The verify subcommand reuses recorded final vectors to recompute scores.
"""

import math
import os
import shutil
import struct
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

import rule_verdict_cpu as v
from binding_portable import checksum
from inquiry import write

VECTOR = struct.Struct("<3072f")
CAPTURE = struct.Struct("<3076f")
ROOT = v.ROOT
BASE = ROOT / "base.bin"
SAMPLE = (48, 49, 108, 109, 72, 84)
DIRECTIONS = {"center": 1, "reverse": -1}
RESULT = ROOT / "result.json"


def dot(x, y):
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def ridge(x, y):
    """Dual Cholesky solve with a penalty relative to mean row energy."""
    n = len(x)
    gram = [[dot(a, b) for b in x] for a in x]
    penalty = 0.01 * math.fsum(gram[i][i] for i in range(n)) / n
    if not (penalty > 0 and math.isfinite(penalty)) or len(y) != n:
        raise ValueError("Degenerate fit")
    L = [[0.0] * n for _ in x]
    z = []
    for i in range(n):
        for j in range(i + 1):
            r = gram[i][j] - dot(L[i][:j], L[j][:j])
            L[i][j] = math.sqrt(r + penalty) if i == j else r / L[j][j]
        z.append((y[i] - dot(L[i][:i], z)) / L[i][i])
    for i in reversed(range(n)):
        z[i] = (z[i] - math.fsum(L[j][i] * z[j] for j in range(i + 1, n))) / L[i][i]
    delta = [dot(col, z) for col in zip(*x, strict=True)]
    factor = max(1.0, max(map(abs, delta)) / 0.10)
    return [q / factor for q in delta], penalty, factor


def capture_rows(path, n):
    with path.open("rb") as f:
        return [CAPTURE.unpack(f.read(CAPTURE.size)) for _ in range(n)]


def margin(stats):
    return stats[0] - stats[1]


def shifts(stats):
    """Shift each decision pair equally, leave the two tool contexts alone."""
    if len(stats) != 48:
        raise ValueError("Expected exactly one panel")
    return [
        -0.5 * (margin(stats[i]) + margin(stats[i + 1])) if i < 24 else 0.0
        for i in range(0, 48, 2)
        for _ in range(2)
    ]


def fit(path):
    select = capture_rows(path, 48)
    return fit_response(
        select, shifts([rec[-4:] for rec in select]), ROOT / "scales.bin"
    )


def fit_response(select, target, f):
    """Regress score shifts on fixed normalized states without editing the tied head."""
    offset = int(subprocess.check_output([v.HEAD, v.BASE, f, "extract"]))
    old, yes, no = VECTOR.iter_unpack(f.read_bytes())
    contrast = [a - b for a, b in zip(yes, no, strict=True)]
    features = [
        [a * b for a, b in zip(rec[:-4], contrast, strict=True)] for rec in select
    ]
    delta, penalty, factor = ridge(features, target)
    if not all(math.isfinite(d) and abs(d) <= 0.10000001 for d in delta):
        raise ValueError("Invalid scale change")
    scales = {
        name: VECTOR.pack(
            *(s * (1 + sign * d) for s, d in zip(old, delta, strict=True))
        )
        for name, sign in DIRECTIONS.items()
    }
    info = {
        "penalty": penalty,
        "divisor": factor,
        "max_change": max(map(abs, delta)),
        "norm": math.sqrt(dot(delta, delta)),
        "offset": offset,
    }
    return info, VECTOR.pack(*old), scales


def compare_files(src, dst, at, old, new):
    if (
        src.stat().st_size != dst.stat().st_size
        or len(old) != len(new)
        or new == old
        or at < 0
    ):
        raise ValueError("Invalid edit size or identity")
    with src.open("rb") as a, dst.open("rb") as b:
        for length in (at, src.stat().st_size - at - len(old)):
            while length > 0:
                take = min(length, 4 << 20)
                if a.read(take) != b.read(take):
                    raise ValueError("Unrelated bytes changed")
                length -= take
            if a.tell() == at and (a.read(len(old)) != old or b.read(len(new)) != new):
                raise ValueError("Wrong normalization weights")


def export(src, dst, at, old, new):
    if src.resolve() == dst.resolve():
        raise ValueError("Never patch the base file")
    with NamedTemporaryFile(dir=dst.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        shutil.copyfile(src, temp)
        with temp.open("r+b") as f:
            f.seek(at)
            f.write(new)
        compare_files(src, temp, at, old, new)
        temp.replace(dst)
    finally:
        temp.unlink(missing_ok=True)
    return checksum(dst)


def replay(file, n, source=BASE):
    out = subprocess.check_output(
        [v.HEAD, v.BASE, file, "score", source, str(n)], text=True
    )
    scores = [tuple(map(float, line.split())) for line in out.splitlines()]
    if len(scores) != n:
        raise ValueError("Missing readouts")
    return scores


def winner(scores):
    a, b, token, c = scores
    if (
        not all(map(math.isfinite, scores))
        or token != int(token)
        or not 0 <= token < 131072
        or token in (v.YES, v.NO)
    ):
        raise ValueError("Malformed logit or competitor")
    return max(
        (v.YES, v.NO, int(token)),
        key=lambda key: ({v.YES: a, v.NO: b, int(token): c}[key], -key),
    )


def verify(scores, truth):
    peak = 0.0
    for est, ref in zip(scores, truth, strict=True):
        if winner(est) != winner(ref) or est[2] != ref[2]:
            raise ValueError("Different top token or competitor")
        peak = max(peak, max(abs(x - y) for x, y in zip(est, ref, strict=True)))
    if peak > 0.00001:
        raise ValueError(f"Logit mismatch {peak}")
    return peak


def identity():
    cfg = v.config()
    if checksum(v.BASE) != cfg["model"] or checksum(v.ADAPTER) != cfg["adapter"]:
        raise ValueError("Mismatched parent")
    return {
        "config": cfg,
        "readout": checksum(v.HEAD),
        "source": checksum(v.HEAD_SOURCE),
    }


def physical(path=BASE):
    """Needs only the complete Select panel. Can run concurrently with held panels."""
    from memory_watch import GIB, available

    if available() < 28 * GIB or shutil.disk_usage(ROOT).free < 8 * GIB:
        raise RuntimeError("Insufficient headroom")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only")
    cfg = identity()
    rows = v.inputs()
    info, old, edits = fit(path)
    subset = [rows[i] for i in SAMPLE]
    fingerprints = {}
    traces = {}
    for name, new in edits.items():
        dst = ROOT / (name + ".gguf")
        fingerprints[name] = export(v.BASE, dst, info["offset"], old, new)
        print("Export verified", name, flush=True)
        traces[name] = v.capture(dst, name, subset)
    traces["rollback"] = v.capture(v.BASE, "rollback", subset)
    if cfg != identity():
        raise ValueError("Changed parent")
    write(
        ROOT / "physical.json",
        {
            "identity": cfg,
            "fit": info,
            "sample": list(SAMPLE),
            "files": fingerprints,
            "traces": traces,
        },
    )
    print("Full CPU sample captured", flush=True)


def ideal(stats):
    result = []
    if len(stats) != 144:
        raise ValueError("Expected three panels")
    for start in range(0, len(stats), 48):
        panel = stats[start : start + 48]
        for (a, b, t, c), d in zip(panel, shifts(panel), strict=True):
            result.append((a + d / 2, b - d / 2, t, c))
    return result


def summarize(rows, stats):
    """Group independent token predictions into paired verdicts and tool controls."""
    if len(rows) != 144 or len(stats) != len(rows):
        raise ValueError("Wrong number of scores")
    result = {}
    for i, split in enumerate(v.SPLITS):
        group = result[split] = {}
        for j, kind in enumerate(v.CONTEXTS):
            offset = 48 * i + 12 * j
            panel = stats[offset : offset + 12]
            subset = rows[offset : offset + 12]
            if any((k, l) != (split, kind) for k, l, *_ in subset):
                raise ValueError("Panel order")
            y = [r[3] for r in subset]
            top = [winner(s) for s in panel]
            info = group[kind] = {
                "correct": [
                    idx for idx, (a, b) in enumerate(zip(y, top, strict=True)) if a == b
                ]
            }
            if j >= 2:
                continue
            info.update(ordered=[], right=[], yes=[], no=[], other=[], reversed=[])
            for left in range(0, 12, 2):
                pos, neg = sorted((left, left + 1), key=lambda ix: y[ix] != v.YES)
                if (y[pos], y[neg]) != (v.YES, v.NO):
                    raise ValueError("Expected opposite directions")
                if margin(panel[pos]) > margin(panel[neg]):
                    info["ordered"].append(left // 2)
                label = {
                    (v.YES, v.NO): "right",
                    (v.YES, v.YES): "yes",
                    (v.NO, v.NO): "no",
                    (v.NO, v.YES): "reversed",
                }.get((top[pos], top[neg]), "other")
                info[label].append(left // 2)
        result[split] = group
    return result


def read_source():
    data = v.read(ROOT / "base.json")
    doc = v.read(ROOT / "physical.json")
    if doc["identity"] != identity() or data["config"] != doc["identity"]["config"]:
        raise ValueError("Changed run identity")
    if (
        data["fingerprint"] != checksum(BASE)
        or BASE.stat().st_size != 144 * CAPTURE.size
    ):
        raise ValueError("Invalid activation file")
    if doc["sample"] != list(SAMPLE):
        raise ValueError("Changed sample")
    info, old, edits = fit(BASE)
    if info != doc["fit"]:
        raise ValueError("Did not replicate fit")
    for name, new in edits.items():
        path = ROOT / (name + ".gguf")
        if doc["files"][name] != checksum(path):
            raise ValueError("Unverified edit")
        compare_files(v.BASE, path, info["offset"], old, new)
    for name in (*DIRECTIONS, "rollback"):
        path = ROOT / (name + ".bin")
        if path.stat().st_size != len(SAMPLE) * CAPTURE.size or doc["traces"][
            name
        ] != checksum(path):
            raise ValueError("Changed replay sample")
    return data, doc


def evaluate():
    data, doc = read_source()
    rows = v.inputs()
    baseline = capture_rows(BASE, len(rows))
    parent = [s[-4:] for s in baseline]
    base_scores = replay(v.BASE, len(rows))
    errors = {"parent": verify(base_scores, parent)}
    if capture_rows(ROOT / "rollback.bin", len(SAMPLE)) != [
        baseline[i] for i in SAMPLE
    ]:
        raise ValueError("Rollback mismatch")
    scores = {"parent": parent}
    for name in DIRECTIONS:
        print("Scoring", name, flush=True)
        scores[name] = replay(ROOT / (name + ".gguf"), len(rows))
        actual = capture_rows(ROOT / (name + ".bin"), len(SAMPLE))
        errors[name] = verify(
            [scores[name][i] for i in SAMPLE], [x[-4:] for x in actual]
        )
    record = {
        "base": data,
        "physical": doc,
        "peaks": errors,
        "scores": scores,
        "bytes": v.BASE.stat().st_size + v.ADAPTER.stat().st_size,
    }
    record["scores_digest"] = v.digest(scores)
    checked(record)
    write(RESULT, record)
    return checked(record)


def checked(doc=None):
    if doc is None:
        doc = v.read(RESULT)
    if doc["base"] != v.read(ROOT / "base.json") or doc["physical"] != v.read(
        ROOT / "physical.json"
    ):
        raise ValueError("Wrong measurements")
    if doc["base"]["fingerprint"] != checksum(BASE):
        raise ValueError("Wrong activation file")
    if doc["bytes"] != v.BASE.stat().st_size + v.ADAPTER.stat().st_size:
        raise ValueError("Changed deployment size")
    if doc["physical"]["sample"] != list(SAMPLE) or doc["physical"]["identity"][
        "source"
    ] != checksum(v.HEAD_SOURCE):
        raise ValueError("Changed controls")
    rows = v.inputs()
    base = capture_rows(BASE, len(rows))
    data = doc["scores"]
    if (
        v.digest({k: [tuple(s) for s in rows] for k, rows in data.items()})
        != doc["scores_digest"]
    ):
        raise ValueError("Changed full readout")
    if set(data) != {"parent", *DIRECTIONS} or [tuple(t) for t in data["parent"]] != [
        s[-4:] for s in base
    ]:
        raise ValueError("Unexpected treatments or parent")
    if doc["base"]["config"]["inputs"] != v.digest(rows):
        raise ValueError("Changed prompts")
    for name in (*DIRECTIONS, "rollback"):
        path = ROOT / (name + ".bin")
        if checksum(path) != doc["physical"]["traces"][name]:
            raise ValueError("Changed sample")
        actual = capture_rows(path, len(SAMPLE))
        if name == "rollback":
            if actual != [base[i] for i in SAMPLE]:
                raise ValueError("Changed rollback")
        elif doc["peaks"][name] != verify(
            [data[name][i] for i in SAMPLE], [s[-4:] for s in actual]
        ):
            raise ValueError("Wrong maximum error")
    if not 0 <= doc["peaks"]["parent"] <= 0.00001:
        raise ValueError("Parent replay failed")
    return {
        k: summarize(rows, s)
        for k, s in {**data, "ideal": ideal(data["parent"])}.items()
    }


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["measure"]:
        v.runner.BUILD.build(v.SOURCE, v.EXE)
        v.build_head()
        v.parent_capture()
        physical()
    elif sys.argv[1:] != ["verify"]:
        raise SystemExit(
            "Use measure for a new run or verify to repeat the full readout and checks."
        )
    print("Verified treatments", list(evaluate()))
