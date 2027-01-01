"""Measure the position and gain of the four-channel intervention after layer 13."""

import math
import struct
from functools import cache
from pathlib import Path

import dense_scale_source_trial as source
import dense_three_trial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

w, j = t.w, t.j
ROOT = w.ROOT / "positions"
SCRIPT = Path(__file__)
EXE = ROOT / "masks"
BUILD = ROOT / "compiled.json"
READY = ROOT / "measured.json"
LABELS = {"YES": 57445, "NO": 14089, "A": 1349, "B": 1398}
GAINS = (1, 0.25, 0.0625, 0.015625)
MASKS = ("earlier", "last", "all")
CELLS = (("pad", 0), *((kind, scale) for scale in GAINS for kind in MASKS))
REC = struct.Struct("<4f")
ENERGY = struct.Struct("<4d")
STRIDE = len(CELLS) * REC.size + ENERGY.size


def code():
    text = source.native.CPP.read_text()

    def rewrite(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Unexpected exchange code")
        text = text.replace(old, new)

    rewrite("ffn_inp-22", "ffn_inp-13")
    rewrite("l_out-22", "l_out-13")
    text = text.replace("layer 22", "layer 13")
    rewrite("    Values pre,", "    float gain = 1;\n    Values pre,")
    rewrite(
        "                std::copy(src.begin()+start, src.begin()+end, tmp.begin()+start);",
        """                if (gain==1) std::copy(src.begin()+start, src.begin()+end, tmp.begin()+start);
                else for (int i=start;i<end;i++)
                    tmp[i]=endpoint[0][i]+gain*(src[i]-endpoint[0][i]);""",
    )
    a = text.index("        for (int mask=0;")
    b = text.index("        check(run(0, -1)", a)
    return (
        text[:a]
        + """        std::array<double,4> energy{};
        for (int i=0;i<n*dim;i++) {
            int part= i<(n-1)*dim ? 0 : 2;
            double x=state.endpoint[0][i], d=state.endpoint[1][i]-x;
            energy[part]+=x*x;
            energy[part+1]+=d*d;
        }
        out.write(reinterpret_cast<const char *>(energy.data()),sizeof(energy));
        auto save=[&](const Values &y) {
            auto top=std::max_element(y.begin(), y.end());
            Score s{y[a],y[b],float(top-y.begin()),*top};
            out.write(reinterpret_cast<const char *>(s.data()),sizeof(s));
        };
        check(run(0,0)==left,"Failed self swap");
        save(left);
        for(float gain:{1.f,.25f,.0625f,.015625f}) {
            state.gain=gain;
            for(int mask:{7,8,15}) {
                auto y=run(0,mask);
                if(gain==1 && mask==15) check(y==right,"Donor mismatch");
                save(y);
            }
        }
        state.gain=1;
"""
        + text[b:]
    )


def build_config():
    return {
        "driver": checksum(SCRIPT),
        "source": digest(code()),
        "native": source.native.checked(),
    }


def built(file=BUILD):
    value = j.c.load(file, build_config())
    if checksum(EXE) != value or EXE.with_suffix(".cpp").read_text() != code():
        raise ValueError("Changed binary")
    return value


def build():
    if BUILD.is_file():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    path = EXE.with_suffix(".cpp")
    path.write_text(code())
    source.f.d.h.stage().z.RUNNER.build(path, EXE)
    j.c.save(BUILD, build_config(), checksum(EXE), built)


def select(qs):
    by = {}
    for q in qs:
        keys = by.setdefault(q.kind, [])
        if q.group not in keys:
            keys.append(q.group)
    if any(len(groups) != 8 for groups in by.values()):
        raise ValueError("Different problem families")
    subset = [i for i, q in enumerate(qs) if q.group in by[q.kind][:2]]
    if len(subset) != 24 * len(by):
        raise ValueError("Incomplete selected groups")
    return subset


@cache
def inputs():
    train = t.r.tr
    data = {"train": (train.questions("train"), train.inputs()["train"])}
    for label, study in t.r.DRAWS.items():
        data[label] = study.study().panel().study()[train.s.TEST], t.r.inputs()[label]
    result = []
    for label, (qs, seq) in data.items():
        for i in select(qs):
            q = qs[i]
            names = train.s.CODES[q.code]
            gold = LABELS[q.answer]
            (other,) = [LABELS[x] for x in names if x != q.answer]
            result.append(
                (
                    label,
                    q.group,
                    q.code,
                    q.direction,
                    q.side,
                    source.row((gold, other), seq[i]),
                )
            )
    if len(result) != 264 or len({tuple(v[-1]) for v in result}) != 264:
        raise ValueError("Invalid membership")
    return result


def config():
    return {
        "driver": checksum(SCRIPT),
        "program": built(),
        "records": digest(inputs()),
        "trained": read(w.READY)["digest"],
        "direct": read(t.marker(t.DIRECT, w.RESET))["digest"],
    }


def decode(blob, seq):
    n = len(seq)
    dup = source.repeats(n)
    if len(blob) != STRIDE * (n + len(dup)):
        raise ValueError("Incomplete exchange")
    for k, i in enumerate(dup, n):
        if blob[k * STRIDE : (k + 1) * STRIDE] != blob[i * STRIDE : (i + 1) * STRIDE]:
            raise ValueError("Changed replicate")
    for i, v in enumerate(seq):
        e = ENERGY.unpack_from(blob, i * STRIDE)
        if not all(math.isfinite(x) and x >= 0 for x in e) or min(e[0], e[2]) <= 0:
            raise ValueError("Invalid energy")
        rows = []
        for k in range(len(CELLS)):
            a, b, win, top = REC.unpack_from(
                blob, i * STRIDE + ENERGY.size + k * REC.size
            )
            if (
                not all(map(math.isfinite, (a, b, win, top)))
                or not win.is_integer()
                or not 0 <= win < 131072
                or max(a, b) > top
                or (win in v[:2] and (a, b)[v.index(win)] != top)
            ):
                raise ValueError("Invalid exchange score")
            rows.append((a - b, int(win)))
        yield (math.sqrt(e[1] / e[0]), math.sqrt(e[3] / e[2])), rows


def checked(file=READY):
    doc = j.c.load(file, config())
    raw = READY.with_suffix(".bin")
    if not 0 < doc["seconds"] < 7200 or checksum(raw) != doc["sha"]:
        raise ValueError("Changed raw replay")
    return list(decode(raw.read_bytes(), [v[-1] for v in inputs()]))


def run():
    if READY.is_file():
        return checked()
    cfg = config()
    size, ref, paths = w.deployment(w.PAD)
    _, other, pair = w.deployment(w.THREE)
    verify = t.r.tr.r.t.a.verify
    if paths[0] != pair[0] or ref["adapter"] == other["adapter"]:
        raise ValueError("Wrong pair")
    seq = [v[-1] for v in inputs()]
    verify(ref, paths)
    verify(other, pair)
    raw, sec = source.f.v.c.base.native.execute(
        size,
        paths,
        seq + [seq[i] for i in source.repeats(len(seq))],
        EXE,
        READY,
        extra=(pair[1],),
    )
    verify(ref, paths)
    verify(other, pair)
    doc = {"sha": checksum(raw), "seconds": sec}
    raw.replace(READY.with_suffix(".bin"))
    j.c.save(READY, cfg, doc, checked)
    print("Verified layer 13 exchanges", len(seq), round(sec, 1), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "three-position-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (source.native.BUILD,),
    )
    yield Work(
        "three-position-swap",
        READY,
        (*j.c.d.job().command[:-2], SCRIPT.name, "swap"),
        (BUILD, w.READY, t.marker(t.DIRECT, w.RESET)),
    )


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run()
