"""Measure standalone GGUF edits on both panels with the GB10 GPU runtime."""

import shutil
import sys
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic

import dense_reasoning_cpu as cpu
import dense_reasoning_lattice as pack
import memory_watch as mem
from binding_portable import buffers, checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
s, b, test = cpu.source, cpu.b, cpu.test
ROOT = pack.ROOT / "gguf"
BASE = "original"
ARMS = (
    BASE,
    pack.GUIDED,
    pack.FULL,
    pack.NEAREST,
    pack.SIGNS,
    pack.SHUFFLE,
    pack.RANDOM,
    pack.CONTENT,
)
MODE = b.DIRECT


def marker(arm, panel):
    if arm not in ARMS or panel not in test.PANELS:
        raise ValueError("Unknown GGUF intervention")
    return ROOT / arm / panel / "measured.json"


@cache
def verified():
    return pack.checked()


@cache
def config(arm, panel):
    marker(arm, panel)
    doc = verified()
    return {
        "code": checksum(SCRIPT),
        "native": {**cpu.profile(pack.MAIN), "cpu": False, "threads": None},
        "device": "cuda",
        "changes": read(pack.DONE)["digest"],
        "tensor": doc["source"] if arm == BASE else doc["edits"][arm]["tensor"],
        "arm": arm,
        "panel": panel,
        "forms": [b.digest(test.cohort(panel).panel(k)) for k in b.FORMS],
    }


@cache
def trial(arm, panel, form):
    unit = isolated(b.ref)
    unit.BATCH = cpu.SLOTS
    unit.ROOT = marker(arm, panel).parent / form
    unit.panel = test.cohort(panel).reference(form).panel
    unit.config = lambda mode: {**config(arm, panel), "form": form, "mode": mode}
    return unit


def swap(path, arm, undo):
    doc = verified()
    source, target = doc["source"], doc["edits"][arm]["tensor"]
    if undo:
        source, target = target, source
    with path.open("r+b") as f:
        f.seek(doc["offset"])
        block = f.read(pack.N)
        if pack.digest(block) != source:
            raise ValueError("Wrong source projection")
        new = pack.patch(block, pack.path(arm).read_bytes())
        if pack.digest(new) != target:
            raise ValueError("Failed assembly")
        f.seek(doc["offset"])
        if f.write(new) != pack.N:
            raise ValueError("Short tensor write")


@contextmanager
def temporary_model(arm):
    original = s.model(pack.MAIN)
    meta = s.meta(pack.MAIN)
    with TemporaryDirectory(dir="/dev/shm") as work:
        if shutil.disk_usage(work).free < meta["bytes"] + 32 * 2**20:
            raise RuntimeError("Need room for one private file")
        # Use an independent file for the unmodified control as well.
        file = Path(work) / "student.gguf"
        shutil.copyfile(original, file)
        if checksum(file) != meta["sha256"]:
            raise ValueError("Different source GGUF")
        if arm != BASE:
            swap(file, arm, False)
        if file.stat().st_size != meta["bytes"]:
            raise ValueError("Changed file size")
        try:
            yield file, checksum(file)
        finally:
            if arm != BASE:
                swap(file, arm, True)
            if checksum(file) != meta["sha256"]:
                raise ValueError("GGUF rollback failed")


def responses(arm, panel):
    keys = []
    for form in b.FORMS:
        unit = trial(arm, panel, form)
        out = unit.checked(MODE)
        if any(n != b.ref.limit(MODE) for _, n, stop in out[1] + out[2] if not stop):
            raise ValueError("Short unfinished response")
        keys.append(read(unit.marker(MODE))["digest"])
    return keys


@cache
def checked(arm, panel, file=None):
    doc = b.ref.STORE.load(file or marker(arm, panel), config(arm, panel))
    if (
        set(doc) != {"model", "bytes", "peak", "startup", "buffers", "forms"}
        or doc["bytes"] != s.meta(pack.MAIN)["bytes"]
        or len(doc["model"]) != 64
        or (doc["model"] == s.meta(pack.MAIN)["sha256"]) != (arm == BASE)
        or not 0 < doc["peak"] < 32 * 2**30
        or not 0 < doc["startup"] < 180
        or not 0 < doc["buffers"].get("model", 0) < 10000
        or doc["forms"] != responses(arm, panel)
    ):
        raise ValueError("Unverified standalone result")
    if panel == test.OTHER and doc["model"] != checked(arm, test.INITIAL)["model"]:
        raise ValueError("Second file changed")
    return doc


def run(arm, panel):
    dest = marker(arm, panel)
    if dest.exists():
        return checked(arm, panel)
    cfg = config(arm, panel)
    if mem.available() < mem.FLOOR + 12 * mem.GIB:
        raise RuntimeError("Insufficient headroom")
    native = s.checked()
    for form in b.FORMS:
        unit = trial(arm, panel, form)
        unit.ROOT.mkdir(parents=True, exist_ok=True)
        for f in (unit.marker(MODE), unit.marker(MODE).with_suffix(".progress")):
            if f.exists():
                f.rename(f.with_suffix(f".interrupted-{f.stat().st_mtime_ns}"))
    with temporary_model(arm) as (file, sha), TemporaryFile(mode="w+b") as log:
        start = monotonic()
        with cpu.mac_core.server(
            file, str(cpu.EXE), slots=cpu.SLOTS, log=log, show_buffers=True
        ) as client:
            startup = monotonic() - start
            engine = cpu.Engine(client, native)
            for form in b.FORMS:
                requests = test.cohort(panel).requests(form)
                if len(requests) != 384 or any(
                    client.tokens(*key) != native[key] for key in requests
                ):
                    raise ValueError("Different input tokens")
                trial(arm, panel, form).run(MODE, engine)
                print("Generated GGUF", arm, panel, form, flush=True)
            peak = cpu.peak(client.pid)
        log.seek(0)
        usage = buffers(log.read().decode(errors="replace"))
        print("CUDA buffers", usage, flush=True)
        data = {
            "model": sha,
            "bytes": file.stat().st_size,
            "startup": startup,
            "peak": peak,
            "buffers": usage,
            "forms": responses(arm, panel),
        }
    b.ref.STORE.save(dest, cfg, data, lambda f: checked(arm, panel, f))
    return checked(arm, panel)


def jobs():
    from campaign import Work

    for arm in ARMS:
        for panel in test.PANELS:
            deps = [pack.DONE]
            if panel == test.OTHER:
                deps.append(marker(arm, test.INITIAL))
            if arm != BASE:
                deps.append(marker(BASE, panel))
            yield Work(
                f"reasoning-lattice-{arm}-{panel}",
                marker(arm, panel),
                ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, arm, panel),
                tuple(deps),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        _, arm, panel = sys.argv
        print("Verified GGUF", arm, panel, run(arm, panel)["bytes"])
