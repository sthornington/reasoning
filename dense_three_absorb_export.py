"""Fold the fitted gain into each surviving Q3_K down scale and its adapter columns."""

import math
import mmap
import struct
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_three_absorb as fit
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "physical"
READY = ROOT / "manifest.json"
BASE, RESET = "reference", "restore"
EDITS, pack, local = fit.EDITS, fit.pack, fit.fit.local
ORDER = (BASE, *EDITS, RESET)
HALF = struct.Struct("<e")


def head(a):
    if a not in ORDER:
        raise ValueError("Unknown experiment")
    return fit.selector.head(fit.ORIGIN, fit.selector.ONLY)


def config():
    return {
        "script": checksum(SCRIPT),
        "stream": checksum(pack.SCRIPT),
        "plan": read(fit.READY)["digest"],
        "source": read(fit.fit.READY)["digest"],
        "head": checksum(head(BASE)),
    }


def folded(raw, gains, rows, adapter):
    span = 512 if adapter else 110
    if not gains or len(raw) != span * rows * len(gains):
        raise ValueError("Incorrect scale layout")
    buf = bytearray(raw)
    for j, g in enumerate(gains):
        if not 1 - fit.BOUND <= g <= 1 + fit.BOUND:
            raise ValueError("Invalid gain")
        if g == 1:
            continue
        for k in range(j * span, len(buf), span * len(gains)):
            for offset in range(k, k + span, 2) if adapter else (k + 108,):
                v = HALF.unpack_from(raw, offset)[0]
                if not math.isfinite(v):
                    raise ValueError("Nonfinite input")
                HALF.pack_into(buf, offset, v * g)
    return buf


def audit(raw, cooked, gains, rows, adapter):
    """Independently walk the flat storage order and verify every code and target."""
    width = 512 if adapter else 110
    if len(raw) != len(cooked) or len(raw) != len(gains) * rows * width:
        raise ValueError("Changed tensor length")
    offset = 0 if adapter else 108
    for k in range(0, len(raw), width):
        gain = gains[(k // width) % len(gains)]
        if raw[k : k + offset] != cooked[k : k + offset]:
            raise ValueError("Changed quantized codes")
        for j in range(k + offset, k + width, 2):
            target = struct.pack("<e", struct.unpack_from("<e", raw, j)[0] * gain)
            if cooked[j : j + 2] != target:
                raise ValueError("Incorrect stored coefficient")


def rewrite(path, gains, adapter):
    targets = {
        f"blk.{i}.ffn_down.weight" + (".lora_a" if adapter else ""): [x for x in v if x]
        for i, v in enumerate(gains)
        if (not adapter or i in (0, *fit.plan.old.ADAPTED))
        and any(x not in (0, 1) for x in v)
    }
    rows = 4 if adapter else pack.W
    with path.open("r+b") as f:
        header, tensors = pack.inspect(f, adapter)
        with mmap.mmap(f.fileno(), 0) as raw:
            for t in tensors:
                if t.name not in targets:
                    continue
                kept = targets.pop(t.name)
                shape = (256 * len(kept), rows) + (() if adapter else (1, 1))
                if tuple(t.shape) != shape or t.kind != (1 if adapter else 11):
                    raise ValueError("Wrong surviving width")
                start = len(header) + t.position
                end = start + t.size
                before = raw[start:end]
                raw[start:end] = folded(before, kept, rows, adapter)
                audit(before, raw[start:end], kept, rows, adapter)
    if targets:
        raise ValueError("Unmatched projection")


def export(paths, record):
    ids, gains, *_ = record
    plain = pack.build(ids, paths)
    source = fit.fit.parent.config()["parent"]
    fit.fit.validate(plain, source, ids)
    for i, file in enumerate(paths):
        rewrite(file, gains, bool(i))
    result = {**plain, "model": checksum(paths[0]), "adapter": checksum(paths[1])}
    fit.fit.validate(result, source, ids)
    return result, plain


def verify(files, original):
    if set(files) != set(ORDER[:-1]) or files[BASE] != original:
        raise ValueError("Changed reference")
    layouts = fit.checked()
    for a in EDITS:
        fit.fit.validate(files[a], fit.fit.parent.config()["parent"], layouts[a][0])
    for n in fit.BUDGETS:
        matched = [files[k + str(n)] for k in fit.METHODS]
        if (
            len({(v["parameters"], v["bytes"]) for v in matched}) != 1
            or len({v["model"] for v in matched}) != len(matched)
            or len({v["adapter"] for v in matched}) != len(matched)
        ):
            raise ValueError("Mismatched physical controls")


def checked(file=READY):
    record = local.STORE.load(file, config())
    verify(record["files"], fit.fit.checked()["files"][fit.ORIGIN])
    return record


@contextmanager
def folder():
    with TemporaryDirectory(dir="/dev/shm", prefix="reason-absorb-") as name:
        yield Path(name) / "model.gguf", Path(name) / "adapter.gguf"


@contextmanager
def opened(a):
    ref = checked()["files"][BASE if a == RESET else a]
    if a in (BASE, RESET):
        with fit.fit.opened(fit.ORIGIN) as paths:
            yield paths
        return
    with folder() as paths:
        got, _ = export(paths, fit.checked()[a])
        if got != ref:
            raise ValueError("Rebuilt student changed")
        yield paths
        local.cut.depth.tr.r.t.a.verify(ref, paths)


def run():
    if READY.exists():
        return checked()
    cfg = config()
    plans = fit.checked()
    fit.selector.checked(fit.ORIGIN)
    original = fit.fit.checked()["files"][fit.ORIGIN]
    if pack.build(fit.start()) != original:
        raise ValueError("Reference did not reproduce")
    files = {BASE: original}
    for a, (_, n) in EDITS.items():
        with folder() as paths:
            files[a], plain = export(paths, plans[a])
            if plain != files[fit.PLAIN + str(n)]:
                raise ValueError("Unscaled slice differs across arms")
            local.cut.depth.tr.r.t.a.verify(files[a], paths)
            print(
                "Verified packed cut",
                a,
                files[a]["parameters"],
                files[a]["bytes"] + head(a).stat().st_size,
                flush=True,
            )
    if cfg != config() or pack.build(fit.start()) != original:
        raise ValueError("Reference changed after export")
    ROOT.mkdir(parents=True, exist_ok=True)
    local.STORE.save(READY, cfg, {"files": files}, checked)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
