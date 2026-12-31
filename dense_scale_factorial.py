"""Verify a complete six-site factorial while retaining just one temporary file pair."""

import hashlib
import mmap
import sys
from contextlib import ExitStack
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import dense_scale_exchange_trial as trial
from binding_portable import checksum
from width_study import read

d, j, c = trial.d, trial.j, trial.c
SCRIPT = Path(__file__)
ROOT = d.ROOT / "factorial"
READY = ROOT / "layout.json"
PANELS = trial.TAG, trial.OTHER
KEYS = "model", "adapter"
BITS = {k: 1 << i for i, k in enumerate(d.SITES)}
FULL = sum(BITS.values())
OLD = {
    0: d.LEFT,
    FULL: d.RIGHT,
    **{v: f"add{k}" for k, v in BITS.items()},
    **{FULL - v: f"omit{k}" for k, v in BITS.items()},
}
NEW = {i: f"mix{i:02d}" for i in range(FULL + 1) if i not in OLD}
LABELS = OLD | NEW
CODES = {m: i for i, m in NEW.items()}


def config():
    return {
        "driver": checksum(SCRIPT),
        "reader": checksum(d.SCRIPT),
        "fixed": read(d.READY)["digest"],
        "source": read(d.parent.READY)["digest"],
        "panels": [read(trial.stage(p).marker(c.RESET))["digest"] for p in PANELS],
    }


def pieces(size, regions, bits):
    cursor = 0
    for start, end, bit in regions:
        if not cursor <= start < end <= size or bit not in BITS.values():
            raise ValueError("Bad byte layout")
        if bit & bits:
            yield 0, cursor, start
            yield 1, start, end
            cursor = end
        else:
            # Consume even unchanged ranges to check layout before proceeding.
            yield 0, cursor, end
            cursor = end
    yield 0, cursor, size


def compose(sources, regions, bits, target=None):
    if len(sources) != 2 or len(sources[0]) != len(sources[1]) or bits not in LABELS:
        raise ValueError("Unexpected source or mask")
    out = hashlib.sha256()
    for i, start, end in pieces(len(sources[0]), regions, bits):
        chunk = memoryview(sources[i])[start:end]
        out.update(chunk)
        if target is not None and target.write(chunk) != len(chunk):
            raise OSError("Short write")
    return out.hexdigest()


def checked(file=READY):
    doc = j.c.load(file, config())
    refs = doc["hashes"]
    sources = d.parent.checked()["refs"]
    fixed = sources | d.checked()["refs"]
    if (
        set(refs) != set(LABELS.values())
        or len({x["model"] for x in refs.values()}) != 64
    ):
        raise ValueError("Incomplete factorial")
    for m in OLD.values():
        if any(refs[m][key] != fixed[m][key] for key in KEYS):
            raise ValueError("Failed to reproduce prior file")
    for key in KEYS:
        if any(len(v[key]) != 64 for v in refs.values()):
            raise ValueError("Broken hash")
        expected = [
            BITS[k]
            for k in (d.SITES if key == "model" else d.ADAPTED)
            for _ in range(3 if key == "model" else 1)
        ]
        regions = doc["regions"][key]
        if sorted(bit for _, _, bit in regions) != expected:
            raise ValueError("Missing tensor ranges")
        list(pieces(d.files(d.LEFT)[KEYS.index(key)].stat().st_size, regions, FULL))
    return doc


def prepare():
    import bit_tensors

    if READY.is_file():
        checked()
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    masks = d.parent.study.checked()
    d.changes(masks)
    gg = bit_tensors.library()
    locations = {}
    refs = {m: {} for m in LABELS.values()}
    for i, key in enumerate(KEYS):
        pair = [gg.GGUFReader(str(d.files(m)[i])) for m in (d.LEFT, d.RIGHT)]
        spans = d.ranges(pair, masks, i == 1)
        ranges = sorted(
            [start, end, BITS[k]] for k, v in spans.items() for start, end in v
        )
        locations[key] = ranges
        sources = [reader.data for reader in pair]
        for bits, m in LABELS.items():
            refs[m][key] = compose(sources, ranges, bits)
        print("Computed", len(refs), key, "fingerprints", flush=True)
    j.c.save(READY, cfg, {"regions": locations, "hashes": refs}, checked)
    print("Verified factorial against fourteen existing deployments", flush=True)


def stage(panel, folder=ROOT):
    if panel not in PANELS:
        raise ValueError("Unknown comparison")
    view = j.d.previous.isolate(trial.replay)
    view.t = trial.t if panel == trial.TAG else trial.second.other.study()
    view.TAG = panel

    def deployment(m):
        if m not in CODES:
            raise ValueError("Unregistered configuration")
        w, base, _ = d.deployment(d.LEFT)
        return (
            w,
            {**base, **checked()["hashes"][m]},
            tuple(folder / (m + suffix) for suffix in (".gguf", ".lora.gguf")),
        )

    return view.build(
        SimpleNamespace(
            ROOT=ROOT, READY=READY, ARMS=tuple(CODES), deployment=deployment
        ),
        SCRIPT,
    )


@cache
def reader(panel):
    return stage(panel)


def write(m, paths, doc):
    for i, (key, path) in enumerate(zip(KEYS, paths, strict=True)):
        with ExitStack() as stack:
            pair = []
            for parent in (d.LEFT, d.RIGHT):
                f = stack.enter_context(d.files(parent)[i].open("rb"))
                pair.append(
                    stack.enter_context(
                        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                    )
                )
            with path.open("xb") as out:
                sha = compose(pair, doc["regions"][key], CODES[m], out)
            if sha != doc["hashes"][m][key] or path.stat().st_size != len(pair[0]):
                raise ValueError("Temporary deployment mismatch")


def run(m):
    layout = checked()
    if m not in CODES and m != c.RESET:
        raise ValueError("Unexpected run")
    with TemporaryDirectory(prefix="temporary-", dir=ROOT) as tmp:
        trials = [stage(p, Path(tmp)) for p in PANELS]
        if m != c.RESET:
            paths = trials[0].t.deployment(m)[2]
            write(m, paths, layout)
        for z in trials:
            z.run(m, trial.t.DIRECT)
            z.checked(m)


def jobs():
    from campaign import Work

    deps = [d.READY, *(trial.stage(p).marker(c.RESET) for p in PANELS)]
    yield Work(
        "factorial-six-prepare",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--factorial-six"),
        tuple(deps),
    )
    deps.append(READY)
    for m in (*CODES, c.RESET):
        markers = [reader(p).marker(m) for p in PANELS]
        yield Work(
            "factorial-six-" + m,
            markers[1],
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.extend(markers)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "prepare":
            prepare()
        else:
            run(sys.argv[1])
