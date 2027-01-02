"""Score frozen GGUFs in the standalone CPU runtime with native input and EOS checks."""

import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from time import monotonic

import dense_reasoning_native_inputs as source
import mac_core
import memory_watch
import portable_reasoning as server_api
from binding_portable import BINS, checksum
from dense_action_parent import isolated
from width_study import read

b, test, MODE = source.b, source.test, source.DIRECT
SCRIPT = Path(__file__)
EXE = BINS / "llama-server"
THREADS = 6
SLOTS = 12
ROOT = source.ROOT / "cpu"
STORE = b.ref.STORE


@cache
def profile(kind):
    source.checked()
    return {
        "script": checksum(SCRIPT),
        "inputs": read(source.DONE)["digest"],
        "code": [checksum(Path(m.__file__)) for m in (mac_core, server_api)],
        "runtime": {p.name: checksum(p) for p in (EXE, *sorted(BINS.glob("lib*.so")))},
        "model": source.meta(kind),
        "threads": THREADS,
        "slots": SLOTS,
        "mode": MODE,
        "cpu": True,
    }


def config(kind, panel, s):
    if panel not in test.PANELS or s not in b.FORMS:
        raise ValueError("Unknown panel")
    return {
        **profile(kind),
        "sample": panel,
        "form": s,
        "data": b.digest(test.cohort(panel).panel(s)),
    }


def marker(kind, panel, s):
    if kind not in source.FORMATS or panel not in test.PANELS or s not in b.FORMS:
        raise ValueError("Unknown condition")
    return ROOT / kind / panel / s / "measured.json"


@cache
def trial(kind, panel, s):
    m = isolated(b.ref)
    m.ROOT = marker(kind, panel, s).parent
    m.panel = test.cohort(panel).reference(s).panel
    m.BATCH = SLOTS

    def settings(mode):
        if mode != MODE:
            raise ValueError("Only direct mode")
        return config(kind, panel, s)

    m.config = settings
    return m


def checked(kind, panel, s, file=None):
    info = STORE.load(file or marker(kind, panel, s), config(kind, panel, s))
    m = trial(kind, panel, s)
    result = m.checked(MODE)
    if (
        set(info) != {"digest", "peak", "startup", "count", "tokens", "inputs"}
        or info["digest"] != read(m.marker(MODE))["digest"]
        or info["inputs"] != 384
        or not 0 < info["startup"] < 160
        or not 0 < info["peak"] < 32 * 2**30
        or info["count"] != len(result[1]) + len(result[2])
        or info["tokens"] != sum(x[1] for x in result[1] + result[2])
    ):
        raise ValueError("Unverified CPU measurement")
    return info


def peak(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:") and line.endswith(" kB"):
            return int(line.split()[1]) * 1024
    raise ValueError("Missing CPU memory measurement")


class Engine:
    def __init__(self, client, inputs):
        self.api = server_api.Portable.__new__(server_api.Portable)
        self.api.client = client
        self.api.slots = SLOTS
        self.api.mode = MODE
        self.inputs = inputs
        self.thinking = False

    def generate(self, prompts, budget):
        if (
            self.thinking
            or budget != b.ref.limit(MODE)
            or memory_watch.available() < memory_watch.FLOOR
        ):
            raise RuntimeError("Unavailable CPU trial")
        rows = self.api.complete(
            [self.inputs[k] for k in prompts], budget, cache_prompt=False
        )
        out = []
        for item in rows:
            text, n, stop = self.api.decode(item, budget)
            if not stop and n != budget:
                raise ValueError("Short unfinished response")
            out.append((text, n + int(stop), stop))
        return out


def run(kind, panel, s):
    path = marker(kind, panel, s)
    cfg = config(kind, panel, s)
    if path.exists():
        return checked(kind, panel, s)
    if memory_watch.available() < memory_watch.FLOOR + 12 * memory_watch.GIB:
        raise RuntimeError("Insufficient headroom for CPU model")
    m = trial(kind, panel, s)
    path.parent.mkdir(exist_ok=True, parents=True)
    # One server per full measurement. Never combine timings or RSS across restarts.
    for f in (m.marker(MODE), m.marker(MODE).with_suffix(".progress")):
        if f.exists():
            f.rename(f.with_suffix(f".interrupted-{f.stat().st_mtime_ns}"))
    start = monotonic()
    with mac_core.server(
        source.model(kind),
        str(EXE),
        slots=SLOTS,
        cpu_threads=THREADS,
        log=subprocess.DEVNULL,
    ) as client:
        startup = monotonic() - start
        requests = test.cohort(panel).requests(s)
        native = source.checked()
        if len(set(requests)) != 384 or any(
            client.tokens(*k) != native[k] for k in requests
        ):
            raise ValueError("GGUF tokenization differs")
        print("Verified CPU inputs", kind, panel, s, len(requests), flush=True)
        model = Engine(client, native)
        m.run(MODE, model)
        result = m.checked(MODE)
        rows = result[1] + result[2]
        meta = {
            "digest": read(m.marker(MODE))["digest"],
            "startup": startup,
            "peak": peak(client.pid),
            "count": len(rows),
            "tokens": sum(t[1] for t in rows),
            "inputs": len(requests),
        }
    STORE.save(path, cfg, meta, lambda f: checked(kind, panel, s, f))
    print(
        "Verified CPU measurements", kind, panel, s, len(rows), meta["peak"], flush=True
    )
    return checked(kind, panel, s)


def evaluate(kind):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Disable CUDA for the CPU reference")
    profile(kind)
    if checksum(source.model(kind)) != source.meta(kind)["sha256"]:
        raise ValueError("GGUF checksum changed")
    for panel in test.PANELS:
        for s in b.FORMS:
            run(kind, panel, s)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) != 2:
            raise ValueError("Expected one GGUF variant")
        evaluate(sys.argv[1])
