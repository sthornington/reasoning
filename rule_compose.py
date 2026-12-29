"""Combine two independently tested, disjoint tensor changes without refitting."""

import shutil
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

import evidence_gain as e
import rule_bridge as b
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = b.ROOT / "composition"
DONE = ROOT / "export.json"
OUTPUT = ROOT / "combined.gguf"
TOOL = "search"
BOTH = "combined"
PATHS = {
    TOOL: e.m.path(e.COMMON),
    "matched": b.path("matched"),
    "raw": b.path("raw"),
    BOTH: OUTPUT,
}
GATE = tuple(b.t.b.f.o.names(b.p.LAYER))
SEARCH = (e.NAME, *(b.t.b.f.o.names(i)[2] for i in (3, 5, 12, 16, 18, 20, 24)))
_sources = ContextVar("composition_sources", default=None)


def job():
    from campaign import Work

    return Work(
        "rule-compose", DONE, ("./torch-run", "rule_compose.py"), (e.DONE, b.DONE)
    )


@contextmanager
def source_snapshot():
    """Share the common ancestors within a report and recheck them on exit."""
    if _sources.get() is not None:
        yield
        return
    state = {}
    token = _sources.set(state)
    try:
        yield
        if state and verified_sources() != state:
            raise ValueError("Composition sources changed during report")
    finally:
        _sources.reset(token)


def config():
    state = _sources.get()
    if state is None:
        return verified_sources()
    if not state:
        state.update(verified_sources())
    return deepcopy(state)


def verified_sources():
    fit = b.checked()
    meta = read(b.DONE)["config"]
    tool = e.checked()["files"][e.COMMON]
    if (
        meta["parameters"] != tool["parameters"]
        or meta["bytes"] != tool["bytes"]
        or tool["widths"] != [b.WIDTH] * 26
    ):
        raise ValueError("Incompatible deployments")
    return {
        "version": 1,
        "gate": list(GATE),
        "search": list(SEARCH),
        "parameters": meta["parameters"],
        "bytes": meta["bytes"],
        "sources": {
            TOOL: tool["sha256"],
            "matched": fit["files"]["matched"]["sha256"],
            "raw": meta["sha256"],
        },
    }


def check_paths(cfg):
    for key, sha in cfg["sources"].items():
        if PATHS[key].stat().st_size != cfg["bytes"] or checksum(PATHS[key]) != sha:
            raise ValueError("Changed input deployment")


def regions(first, second):
    if (
        set(first) & set(second)
        or set(first) != set(GATE)
        or set(second) != set(SEARCH)
    ):
        raise ValueError("Unexpected tensor changes")
    return {**first, **second}


def changes(base, other):
    import numpy as np

    edits = {}
    pos = 0
    for v, w in zip(
        sorted(base.tensors, key=lambda x: x.data_offset),
        sorted(other.tensors, key=lambda x: x.data_offset),
        strict=True,
    ):
        a = v.data_offset
        if (
            a != w.data_offset
            or a < pos
            or v.name != w.name
            or v.tensor_type != w.tensor_type
            or v.data.shape != w.data.shape
            or not np.array_equal(base.data[pos:a], other.data[pos:a])
        ):
            raise ValueError("Metadata or layout changed")
        pos = a + v.data.nbytes
        if not np.array_equal(v.data, w.data):
            edits[v.name] = (a, pos)
    if not np.array_equal(base.data[pos:], other.data[pos:]):
        raise ValueError("Unexpected tail")
    return edits


def checked():
    doc = read(DONE)
    cfg = config()
    data = doc["data"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or len(data["sha256"]) != 64
        or data["sha256"] in cfg["sources"].values()
        or OUTPUT.stat().st_size != cfg["bytes"]
    ):
        raise ValueError("Unverified combined deployment")
    return data


def run():
    import numpy as np

    import bit_tensors

    gg = bit_tensors.library()
    cfg = config()
    check_paths(cfg)
    ROOT.mkdir(exist_ok=True, parents=True)
    raw, gate, tool = [gg.GGUFReader(str(PATHS[k])) for k in ("raw", "matched", TOOL)]
    moved = changes(raw, gate)
    retained = changes(raw, tool)
    expected = regions(moved, retained)
    tmp = OUTPUT.with_suffix(".partial")
    shutil.copyfile(PATHS[TOOL], tmp)
    with tmp.open("r+b") as out:
        for start, stop in moved.values():
            out.seek(start)
            if out.write(gate.data[start:stop].tobytes()) != stop - start:
                raise ValueError("Incomplete copy")
    saved = gg.GGUFReader(str(tmp))
    if (
        sum(int(t.n_elements) for t in saved.tensors) != cfg["parameters"]
        or tmp.stat().st_size != cfg["bytes"]
        or changes(raw, saved) != expected
    ):
        raise ValueError("Wrong exported union")
    for tag, (start, stop) in expected.items():
        source = gate if tag in moved else tool
        if not np.array_equal(saved.data[start:stop], source.data[start:stop]):
            raise ValueError("Repacking changed a tensor")
    data = {"sha256": checksum(tmp)}
    check_paths(cfg)
    if OUTPUT.exists() and checksum(OUTPUT) != data["sha256"]:
        raise ValueError("Different earlier export")
    tmp.replace(OUTPUT)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print("Verified union of", len(moved), "logic and", len(retained), "tool tensors")


if __name__ == "__main__":
    run()
