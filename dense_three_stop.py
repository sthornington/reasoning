"""Exchange three disjoint regions while the student decides whether to stop."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_opening as opening
from binding_portable import checksum
from skills_probe import digest
from width_study import read

b = opening.b
w, j, source = b.w, b.j, b.source
SCRIPT = Path(__file__)
ROOT = b.ROOT / "stop"
BUILD = ROOT / "compiled.json"
EXE = ROOT / "stop"
TRAIN, TEST = "capture", "exchange"
TRACE, READY = ROOT / "train.json", ROOT / "decisions.json"
EOS = 2
MASKS = (0, 3, 4, 7, 8, 11, 12, 15)
REC = struct.Struct("<3f")
STRIDE = REC.size * len(MASKS)


def code():
    text = source.native.CPP.read_text()
    for old, new in (
        ("ffn_inp-22", "ffn_inp-13"),
        ("l_out-22", "l_out-13"),
        ("boundary(ids, 4), n-1, n", "n-2, n-1, n"),
    ):
        if text.count(old) != 1:
            raise ValueError("Missing native boundary")
        text = text.replace(old, new)
    start = text.index("        auto right = run(1, -1);")
    end = text.index("        check(bool(out)", start)
    return (
        text[:start].replace("layer 22", "layer 13")
        + """
        check(a==2 && (ids.back()==57445 || ids.back()==14089 ||
              ids.back()==1349 || ids.back()==1398), "Bad answer suffix");
        if (b==3) {
            check(state.pre.size()==size_t(n*dim), "Incomplete training prompt");
            out.write(reinterpret_cast<const char*>(state.pre.data()),n*dim*sizeof(float));
        } else {
            check(ids.back()==b, "Prefix mismatch");
            auto right = run(1,-1);
            check(run(1,0)==left, "Reverse exchange failed");
            for (int mask:{0,3,4,7,8,11,12,15}) {
                auto y = run(0,mask);
                if (mask==0) check(y==left, "Self exchange failed");
                if (mask==15) check(y==right, "Forward exchange failed");
                auto top=std::max_element(y.begin(), y.end());
                float winner=float(top-y.begin()), stop=y[a];
                y[a]=-INFINITY;
                std::array<float,3> score{stop,*std::max_element(y.begin(),y.end()),winner};
                out.write(reinterpret_cast<const char*>(score.data()),sizeof(score));
            }
            check(run(0,-1)==left, "Rollback failed");
        }
"""
        + text[end:]
    )


def build_config():
    return {
        "driver": checksum(SCRIPT),
        "cpp": digest(code()),
        "base": source.native.checked(),
    }


def built(file=BUILD):
    value = j.c.load(file, build_config())
    if checksum(EXE) != value or EXE.with_suffix(".cpp").read_text() != code():
        raise ValueError("Different stop replay code")
    return value


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    path = EXE.with_suffix(".cpp")
    path.write_text(code())
    source.f.d.h.stage().z.RUNNER.build(path, EXE)
    j.c.save(BUILD, build_config(), checksum(EXE), built)


def suffixes(prefix, labels, train):
    if (
        len(prefix) >= 512
        or len(set(labels)) != 2
        or not set(labels) <= set(b.LABELS.values())
    ):
        raise ValueError("Invalid answer pair or prefix")
    return [source.row((EOS, 3 if train else y), [*prefix, y]) for y in labels]


@cache
def cases(mode):
    if mode == TRAIN:
        tr = w.tr
        prompts = tr.inputs()["train"]
        pairs = [
            [b.LABELS[x] for x in tr.s.CODES[q.code]] for q in tr.questions("train")
        ]
        items = [
            request
            for prefix, labels in zip(prompts, pairs, strict=True)
            for request in suffixes(prefix, labels, True)
        ]
        n = 576
    elif mode == TEST:
        items = [
            request
            for label, *_, seq in b.inputs()
            if label != "train"
            for request in suffixes(seq[3:-1], seq[:2], False)
        ]
        n = 384
    else:
        raise ValueError("Unknown stop comparison")
    if len(items) != n or len({tuple(v[3:-1]) for v in items}) != n:
        raise ValueError("Unexpected stop prefixes")
    return items


def config(mode):
    return {
        "driver": checksum(SCRIPT),
        "program": built(),
        "mode": mode,
        "prefixes": digest(cases(mode)),
        "files": read(w.READY)["digest"],
        "boundary": read(b.READY)["digest"],
    }


def parse(blob):
    if len(blob) != STRIDE:
        raise ValueError("Invalid replay size")
    result = []
    for a, z, win in REC.iter_unpack(blob):
        if not (
            math.isfinite(a)
            and math.isfinite(z)
            and win.is_integer()
            and 0 <= win < 131072
        ) or (a != z and (win == EOS) != (a > z)):
            raise ValueError("Invalid stop score")
        result.append((a - z, int(win)))
    return result


def validate(raw, mode, seq):
    # Fixed precision activations stay on disk. Repeated inputs must agree bit for bit.
    dup = source.repeats(len(seq))
    size = lambda v: v[2] * w.W * 4 if mode == TRAIN else STRIDE
    result = []
    offsets = []
    with raw.open("rb") as f:
        for row in seq:
            offsets.append(f.tell())
            blob = f.read(size(row))
            if len(blob) != size(row):
                raise ValueError("Short activation record")
            if mode == TEST:
                result.append(parse(blob))
        for i in dup:
            n = size(seq[i])
            repeated = f.read(n)
            end = f.tell()
            f.seek(offsets[i])
            if f.read(n) != repeated:
                raise ValueError("Repeat changed")
            f.seek(end)
        if f.read(1):
            raise ValueError("Extra prefixes")
    return result


def check(mode, file=None):
    dest = TRACE if mode == TRAIN else READY
    doc = j.c.load(file or dest, config(mode))
    raw = dest.with_suffix(".bin")
    if not 0 < doc["seconds"] < 3600 or checksum(raw) != doc["sha"]:
        raise ValueError("Modified stop replay")
    return validate(raw, mode, cases(mode))


def run(mode):
    dest = TRACE if mode == TRAIN else READY
    if dest.is_file():
        return check(mode)
    cfg = config(mode)
    size, ref, paths = w.deployment(w.PAD)
    _, alt, pair = w.deployment(w.THREE)
    if paths[0] != pair[0] or ref["adapter"] == alt["adapter"]:
        raise ValueError("Wrong matched deployment")
    verify = w.tr.r.t.a.verify
    verify(ref, paths)
    verify(alt, pair)
    rows = cases(mode)
    raw, sec = source.f.v.c.base.native.execute(
        size,
        paths,
        rows + [rows[i] for i in source.repeats(len(rows))],
        EXE,
        dest,
        extra=(pair[1],),
    )
    verify(ref, paths)
    verify(alt, pair)
    doc = {"sha": checksum(raw), "seconds": sec}
    raw.replace(dest.with_suffix(".bin"))
    j.c.save(dest, cfg, doc, lambda file: check(mode, file))
    print("Verified stop experiment", mode, len(rows), round(sec, 1), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "three-stop-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (b.READY,),
    )
    for mode, path in [(TRAIN, TRACE), (TEST, READY)]:
        yield Work(
            "three-stop-" + mode,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, mode),
            (BUILD, w.READY, b.READY, opening.marker(w.THREE)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
