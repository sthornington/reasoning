"""Collect final-position query and head output, with three candidate keys."""

import math
import subprocess
import sys
from pathlib import Path

import dense_source_digits as data
from binding_portable import checksum
from skills_probe import digest
from width_study import read

cap, c = data.cap, data.source.n.c
PEAK, WIDE = FILES = (cap.PEAK, cap.WIDE)
L, D, Q, K = 26, 128, 4096, 1024
WIDTH = Q * 2 + 3 * K
SOURCE = Path("dense_source_tap.cpp")


def folder(k):
    if k not in FILES:
        raise ValueError("Unknown layout")
    return data.ROOT / k


def trace(k):
    return folder(k) / "attention.bin"


def marker(k):
    return folder(k) / "features.json"


def executable(k):
    return folder(k) / "capture"


def sources(k, info):
    stage = cap.stage(k)
    header, body, code = stage.sources(*stage.shape(info))
    spot = "j>=tap.n-int(tap.feature.size()/FF)"
    if body.count(spot) != 1 or code.count("int main(") != 1:
        raise ValueError("Changed observer")
    return (
        header,
        body.replace(spot, "j==tap.n-1"),
        SOURCE.read_text() + code[code.index("int main(") :],
    )


def setup(k, build=False):
    stage = cap.stage(k)
    info, files = stage.prior.pack.verify(k)
    code = sources(k, info)
    if build:
        folder(k).mkdir(parents=True, exist_ok=True)
        for path, text in zip(
            ("network_head.h", "network_body.h", "observe.cpp"), code, strict=True
        ):
            (folder(k) / path).write_text(text)
        stage.e.m.p.p.BUILD.build(folder(k) / "observe.cpp", executable(k))
    return {
        "layer": k,
        "study": checksum(Path(__file__)),
        "source": digest(code),
        "exe": checksum(executable(k)),
        "runtime": stage.e.m.p.runtime(),
        "inputs": read(data.READY)["digest"],
        "cases": data.cfg(),
        **{q: info[q] for q in ("model", "adapter", "parameters", "bytes")},
    }, files


def verify(rows, n):
    if len(rows) != n:
        raise ValueError("Wrong count")
    for entry in rows:
        token, *scores = entry
        if (
            type(token) != int
            or not 0 <= token < 131072
            or len(scores) != 10
            or not all(math.isfinite(v) for v in scores)
            or (token in data.DIGITS and scores[token - 1048] != max(scores))
        ):
            raise ValueError("Invalid logits")
    return rows


def checked(k, path=None):
    doc = c.load(path or marker(k), setup(k)[0])
    if (
        trace(k).stat().st_size != data.N * L * WIDTH * 4
        or checksum(trace(k)) != doc["trace"]
    ):
        raise ValueError("Different attention records")
    verify(doc["rows"], data.N)
    return doc


def forward(k, files, output, log, site=None):
    setup_line = "-" if site is None else " ".join(map(str, site))
    prompts = data.checked()
    commands = [str(data.N) + " " + setup_line]
    commands.extend(
        " ".join(map(str, [len(x), *pos, *x])) for _, _, x, pos, _, _ in prompts
    )
    with log.open("wb") as err:
        raw = subprocess.check_output(
            [executable(k), *files, output, "gpu"],
            input=("\n".join(commands) + "\n").encode(),
            stderr=err,
            env=cap.stage(k).e.m.p.env(),
        )
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Partial offload")
    results = []
    for line in raw.decode().splitlines():
        winner, *scores = line.split()
        results.append([int(winner), *map(float, scores)])
    return verify(results, (1 if site is None else 5) * data.N)


def capture(k):
    if marker(k).exists():
        return checked(k)
    cfg, files = setup(k, True)
    dst = trace(k).with_suffix(".partial")
    rows = forward(k, files, dst, folder(k) / "capture.log")
    dst.replace(trace(k))
    c.save(
        marker(k),
        cfg,
        {"rows": rows, "trace": checksum(trace(k))},
        lambda p: checked(k, p),
    )
    print("Verified all attention sites", k, len(rows), flush=True)


def jobs():
    from campaign import Work

    yield data.job()
    for k in FILES:
        yield Work(
            "source-attention-" + k,
            marker(k),
            (*cap.d.CMD[:-1], "dense_source_tap.py", k),
            (data.READY, cap.stage(k).marker(k)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        capture(sys.argv[1])
