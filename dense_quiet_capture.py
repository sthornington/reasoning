"""Collect both endpoint trajectories used to separate adapter responses."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_shared as shared
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f = shared.f
cap, p, c = f.cap, f.p, f.c
wide = cap.a
ROOT = f.ROOT / "quiet"
WIDE = p.BASE
LAYOUTS = (WIDE, p.CONDITIONAL, p.LOCAL)
OFF, ON = "bare", "active"
READY = ROOT / "built.json"


def adapter(k):
    return c.TOOL if k == WIDE else shared.adapter(k, shared.SHARED)


def sizes(k):
    if k not in LAYOUTS:
        raise ValueError("Unknown layout")
    return p.f.FULL if k == WIDE else p.f.WIDTH


def code(width):
    if width not in {p.f.WIDTH, p.f.FULL}:
        raise ValueError("Unknown width")
    text = wide.code() if width == p.f.FULL else cap.source()
    begin = text.index("    auto *adapter = ")
    end = text.index("    int count;", begin)
    return (
        text[:begin]
        + '    check(batch,"No batch");\n    if (std::strcmp(argv[2],"none")) {\n'
        + text[begin:end]
        + "    }\n"
        + text[end:]
    )


def exe(width):
    return ROOT / ("capture-" + str(width))


def setup():
    return {
        "source": checksum(Path(__file__)),
        "cases": digest(cap.cases()),
        "native": [digest(code(w)) for w in (p.f.FULL, p.f.WIDTH)],
        "runtime": c.d.capture_config(),
        "inputs": wide.config(),
        "shared": read(shared.DONE)["digest"],
        "cuts": read(p.DONE)["digest"],
    }


def built(path=READY):
    doc = c.load(path, setup())
    for width in (p.f.FULL, p.f.WIDTH):
        if doc[str(width)] != checksum(exe(width)) or exe(width).with_suffix(
            ".cpp"
        ).read_text() != code(width):
            raise ValueError("Changed native sampler")
    return doc


def build():
    if READY.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = setup()
    doc = {}
    for w in (p.f.FULL, p.f.WIDTH):
        binary = exe(w)
        src = binary.with_suffix(".cpp")
        src.write_text(code(w))
        c.trace.v.runner.BUILD.build(src, binary)
        doc[str(w)] = checksum(binary)
    c.save(READY, cfg, doc, built)


def marker(k, mode):
    sizes(k)
    if mode not in (ON, OFF) or (k == WIDE and mode == ON):
        raise ValueError("Use the archived active parent capture")
    return ROOT / (k + "-" + mode + ".json")


def config(k, mode):
    marker(k, mode)
    sha = (
        c.setup()["reference"]["model"] if k == WIDE else p.files()["files"][k]["model"]
    )
    prior = read(shared.DONE)["data"]["files"] if mode == ON else {}
    return {
        "binary": built(),
        "source": read(READY)["digest"],
        "layout": k,
        "model": sha,
        "adapter": prior[k][shared.SHARED] if mode == ON else None,
    }


def stride(k):
    return 4 * (wide.LAYERS * wide.COUNT + 26) * sizes(k)


def checked(k, mode, file=None):
    path = marker(k, mode)
    doc = c.load(file or path, config(k, mode))
    for ext, n in ((".bin", stride(k)), (".res", c.trace.STRIDE)):
        raw = path.with_suffix(ext)
        if raw.stat().st_size != 768 * n or doc[ext] != checksum(raw):
            raise ValueError("Capture changed")
    return doc


def split(src, hidden, residual, reference, n, step):
    for j in range(780):
        index = j if j < 768 else (j - 768) * 64
        x = src.read(n)
        r = src.read(step)
        if len(x) != n or len(r) != step:
            raise ValueError("Truncated observer")
        if j < 768:
            if j >= 512 and r != reference.read(step):
                raise ValueError("Native states changed with observer")
            hidden.write(x)
            residual.write(r)
        else:
            hidden.seek(index * n)
            residual.seek(index * step)
            if x != hidden.read(n) or r != residual.read(step):
                raise ValueError("Different activation on replay")
    if src.read(1) or reference.read(1):
        raise ValueError("Extra bytes")


def run(k, mode):
    dest = marker(k, mode)
    if dest.exists():
        return checked(k, mode)
    cfg = config(k, mode)
    model = p.paths(k)[0]
    tool = adapter(k) if mode == ON else None
    if tool and checksum(tool) != cfg["adapter"]:
        raise ValueError("Wrong starting adapter")
    batch = cap.cases()
    rows = batch + batch[::64]
    payload = (
        str(len(rows)) + "\n" + "".join(" ".join(map(str, x)) + "\n" for x in rows)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    with TemporaryDirectory(dir=ROOT) as folder:
        raw, ref, features, states = [
            Path(folder) / name for name in ("raw.bin", "ref.bin", "features", "states")
        ]
        c.d.capture_file(
            model, cfg["model"], c.d.inputs(), ref, adapter=tool, held=True
        )
        log = dest.with_suffix(".log")
        with log.open("wb") as fp:
            subprocess.run(
                [exe(sizes(k)), model, tool or "none", raw, "4"],
                stderr=fp,
                input=payload,
                env=env,
                text=True,
                check=True,
            )
        if (
            b"offloaded 27/27 layers to GPU" not in log.read_bytes()
            or checksum(model) != cfg["model"]
            or (tool and checksum(tool) != cfg["adapter"])
        ):
            raise ValueError("Changed deployment")
        with (
            raw.open("rb") as src,
            features.open("w+b") as out,
            states.open("w+b") as residual,
            ref.open("rb") as prior,
        ):
            split(src, out, residual, prior, stride(k), c.trace.STRIDE)
        doc = {}
        for ext, file in ((".bin", features), (".res", states)):
            doc[ext] = checksum(file)
            file.replace(dest.with_suffix(ext))
    c.save(dest, cfg, doc, lambda file: checked(k, mode, file))
    print(
        "Verified",
        k,
        mode,
        "768 feature sets, 256 reference traces and 12 repeats",
        flush=True,
    )


def data(k, mode):
    import numpy as np

    if k == WIDE and mode == ON:
        return p.measurements()[1], np.memmap(
            wide.BINARY, mode="r", dtype="<f4", shape=(768, 25, 5, sizes(k))
        )
    x = np.memmap(
        marker(k, mode).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(768, 151, sizes(k)),
    )
    return x[:, -26:], x[:, :125].reshape(768, 25, 5, sizes(k))


def jobs():
    from campaign import Work

    prefix = (*c.d.job().command[:-2], "dense_quiet_capture.py")
    yield Work("quiet-sampler", READY, (*prefix, "build"), (wide.SEEN, shared.DONE))
    for k in LAYOUTS:
        for mode in (OFF,) if k == WIDE else (OFF, ON):
            yield Work(
                "quiet-capture-" + k + "-" + mode,
                marker(k, mode),
                (*prefix, k, mode),
                (READY,),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            build()
        else:
            run(*sys.argv[1:])
