"""Record all layer 22 down inputs on training prompts and separate evidence histories."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_factor_fit as d
from binding_portable import checksum
from skills_probe import digest
from width_study import read

h, tr, c, j = d.h, d.tr, d.c, d.j
SCRIPT = Path(__file__)
ROOT = d.ROOT / "context"
BUILD = ROOT / "native.json"
EXE = ROOT / "capture-context"
READY = ROOT / "features.json"
SOURCE = d.SOURCE
TRAIN = 288
COUNT = 384
TOTAL = TRAIN + 2 * COUNT
HOLD = TRAIN + COUNT
DUP = tuple(range(0, TOTAL, 48))
TAIL = tr.f.W * 4 + c.trace.REC.size


@cache
def prompts():
    data = tr.inputs()
    evidence = [x for x, _ in d.f.steps.d.checked()]
    rows = data["train"] + evidence
    if (
        len(rows) != TOTAL
        or len(data["train"]) != TRAIN
        or evidence[:COUNT] != data["guards"]
        or len(set(map(tuple, rows))) != TOTAL
        or max(map(len, rows)) > 512
        or {tuple(seq) for name in tr.trial.PRIMARY for seq in data[name]}
        & set(map(tuple, rows))
    ):
        raise ValueError("Unexpected split")
    return rows


def code():
    original = h.stage().code(SOURCE)
    start = original.index("        int j=0;")
    end = original.index("        tap.seen=true;", start)
    source = (
        original[:start]
        + """
        tap.sample.resize(tap.n*hidden);
        ggml_backend_tensor_get(t,tap.sample.data(),0,tap.sample.size()*sizeof(float));
        for(auto v: tap.sample) check(std::isfinite(v),"Invalid down input");
"""
        + original[end:]
    )
    fixed = "state.sample.data()),4*hidden*sizeof(float)"
    if source.count(fixed) != 1:
        raise ValueError("Unexpected input writer")
    return source.replace(
        fixed, "state.sample.data()),state.sample.size()*sizeof(float)"
    )


def spec():
    return {"capture": checksum(SCRIPT), "code": digest(code()), "native": h.built()}


def built(path=BUILD):
    value = j.c.load(path, spec())
    if value != checksum(EXE):
        raise ValueError("Changed native executable")
    return value


def build():
    if BUILD.is_file():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(code())
    h.stage().z.RUNNER.build(cpp, EXE)
    j.c.save(BUILD, spec(), checksum(EXE), built)


def config():
    return {
        "script": checksum(SCRIPT),
        "exe": built(),
        "original": read(h.stage().marker(SOURCE))["digest"],
        "ref": tr.deployment(SOURCE)[1],
        "prompts": digest(prompts()),
        "duplicate": list(DUP),
    }


def offsets(lengths, width):
    out = [0]
    for n in lengths:
        if not 4 < n <= 512:
            raise ValueError("Invalid context")
        out.append(out[-1] + 4 * width * n + TAIL)
    return out


def verify(path):
    base = h.stage()
    base.checked(SOURCE, verify=True)
    step = h.width(SOURCE) * 4
    ids = prompts()
    ns = list(map(len, ids))
    ends = offsets(ns + [ns[i] for i in DUP], step // 4)
    if path.stat().st_size != ends[-1]:
        raise ValueError("Missing full histories")
    with (
        base.marker(SOURCE).with_suffix(".bin").open("rb") as old,
        path.open("rb") as new,
    ):
        for i, n in enumerate(ns[:HOLD]):
            k = i if i < TRAIN else i + tr.TOTAL - COUNT - TRAIN
            old.seek(k * base.stride(SOURCE))
            for ix in (0, n // 2, n - 2, n - 1):
                new.seek(ends[i] + step * ix)
                if old.read(step) != new.read(step):
                    raise ValueError("Different hidden features")
            if old.read(TAIL) != new.read(TAIL):
                raise ValueError("Layer outputs or scores changed")
        for k, i in enumerate(DUP, TOTAL):
            new.seek(ends[i])
            buf = new.read(ends[i + 1] - ends[i])
            new.seek(ends[k])
            if buf != new.read(len(buf)):
                raise ValueError("Full-position replay changed")


def checked(file=READY, verify_data=False):
    doc = j.c.load(file, config())
    raw = READY.with_suffix(".bin")
    lengths = list(map(len, prompts()))
    if (
        doc["sizes"] != lengths
        or not 0 < doc["seconds"] < 900
        or raw.stat().st_size
        != offsets(lengths + [lengths[i] for i in DUP], h.width(SOURCE))[-1]
    ):
        raise ValueError("Invalid input records")
    if verify_data:
        if checksum(raw) != doc["sha"]:
            raise ValueError("Changed capture")
        verify(raw)
    return doc


def run():
    if READY.is_file():
        return checked(verify_data=True)
    cfg = config()
    w, ref, paths = tr.deployment(SOURCE)
    tr.r.t.a.verify(ref, paths)
    ids = prompts()
    raw, seconds = c.base.native.execute(
        w, paths, ids + [ids[i] for i in DUP], EXE, READY
    )
    tr.r.t.a.verify(ref, paths)
    verify(raw)
    doc = {"sizes": list(map(len, ids)), "seconds": seconds, "sha": checksum(raw)}
    raw.replace(READY.with_suffix(".bin"))
    j.c.save(READY, cfg, doc, lambda p: checked(p, True))
    print(
        "Verified all positions",
        TOTAL,
        sum(doc["sizes"]),
        round(seconds, 2),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield Work(
        "context-input-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (h.BUILD,),
    )
    yield Work(
        "context-input-histories",
        READY,
        (*j.c.d.job().command[:-2], SCRIPT.name, "capture"),
        (BUILD, h.stage().marker(SOURCE), d.HELD),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            build()
        else:
            run()
