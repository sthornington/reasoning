"""Capture paired language states along known training continuations on the CPU."""

import os
import struct
import subprocess
from functools import cache
from pathlib import Path

import dense_three_receipts_native as b
from binding_portable import checksum

SCRIPT = Path(__file__)
q, z, n = b.q, b.z, b.n
ROOT = q.ROOT / "trace"
DONE = ROOT / "verified.json"
MODEL = z.f.MODEL


def config():
    return {
        "script": checksum(SCRIPT),
        "native": b.native.built(),
        "tasks": q.validate(),
        "body": z.export.engine().deployment(MODEL)[1],
        "driver": checksum(b.SCRIPT),
    }


def execute(dest, paths, prompts, arm, targets=None):
    if (arm == "trace") != (targets is not None) or (
        targets is not None and len(targets) != len(prompts)
    ):
        raise ValueError("Unexpected continuation")
    rows = []
    for i in [*range(len(prompts)), *n.z.trial.stage.b.d.source.repeats(len(prompts))]:
        v = n.prior.encode(prompts[i])
        line = " ".join(map(str, [len(v), *v]))
        if targets is not None:
            line += " " + targets[i]
        rows.append(line)
    feed = str(len(rows)) + "\n" + "\n".join(rows) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")
    log = dest.with_suffix(".log")
    lib = n.z.trial.stage.b.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        LD_LIBRARY_PATH=str(lib) + os.pathsep + os.getenv("LD_LIBRARY_PATH", ""),
    )
    with log.open("wb") as out:
        subprocess.run(
            [b.native.EXE, *paths, tmp, "3", arm],
            env=env,
            input=feed,
            text=True,
            stderr=out,
            check=True,
        )
    if "layers to GPU" in log.read_text(
        errors="replace"
    ) and "offloaded 0/" not in log.read_text(errors="replace"):
        raise ValueError("Unexpected GPU")
    Path(str(tmp) + ".ids").replace(dest.with_suffix(".ids"))
    tmp.replace(dest.with_suffix(".bin"))
    return n.hashes(dest)


def records(data):
    if len(data) != len(q.training()) * b.STRIDE:
        raise ValueError("Wrong state count")
    for row, offset in enumerate(range(0, len(data), b.STRIDE)):
        steps = struct.unpack_from("<i", data, offset)[0]
        if not 2 <= steps <= b.MAXTOK:
            raise ValueError("Unexpected training length")
        for k in range(steps):
            pos = offset + 4 + k * b.STEPSIZE
            gold, raw = struct.unpack_from("<ii", data, pos)
            if (
                (gold == 2) != (k == steps - 1)
                or not 0 <= gold < 131072
                or not 0 <= raw < 131072
            ):
                raise ValueError("Wrong training token")
            yield row, k, gold, raw, pos + 8
        if any(data[offset + 4 + steps * b.STEPSIZE : offset + b.STRIDE]):
            raise ValueError("Unexpected padding")


@cache
def checked(file=DONE):
    if n.STORE.load(file, config()) != n.hashes(DONE):
        raise ValueError("Changed trace")
    count = len(q.training())
    n.check_rows(DONE, b.STRIDE, count)
    with DONE.with_suffix(".bin").open("rb") as stream:
        raw = stream.read(count * b.STRIDE)
    rows = list(records(raw))
    return raw, rows


def run():
    if DONE.is_file():
        return checked()
    cfg = config()
    prompts, targets = zip(*q.training(), strict=True)
    with z.export.engine().active(MODEL) as files:
        values = execute(DONE, files, prompts, "trace", targets)
    n.STORE.save(DONE, cfg, values, checked)
    _, rows = checked()
    print(
        "Verified training steps",
        len(rows),
        sum(x == y for _, _, x, y, _ in rows),
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "receipts-open-trace",
        DONE,
        ("flock", ".local/open-receipts.lock", "python3", "-Bu", SCRIPT.name),
        (b.native.BUILD, q.t.marker(q.t.GPU)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
