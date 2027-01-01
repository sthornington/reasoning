"""Cross the detector and action coordinate while retaining recipient logits."""

import struct
import sys
from pathlib import Path

import dense_three_refold_trial as trial
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, x, t, e = trial.fit, trial.x, trial.t, trial.e
SCRIPT = Path(__file__)
ROOT = f.ROOT / "decisions"
EXE, BUILD = ROOT / "cross", ROOT / "native.json"
BASE, CUT = ARMS = (f.g.BASE, f.ALL)
POINT = struct.Struct("<27i")
REPEATS = tuple(range(1, x.N, 31))


def program():
    code = x.program(t.MAIN)
    a = code.index("            best=bridge.choose(p,best);")
    b = code.index("        check(bool(raw)", a)
    return (
        code[:a]
        + """
            check(step==0 && bridge.mode==4,"Unexpected mode");
            int32_t out[27]={bridge.slot,int(bridge.decision[24]>=0.7f),best,
                              bridge.choose(p,best)};
            const float score=bridge.decision[24];
            bridge.decision[24]=1.f;
            for(int k=0;k<23;k++) {
                bridge.slot=k;
                out[k+4]=bridge.choose(p,best);
            }
            bridge.slot=out[0];
            bridge.decision[24]=score;
            check(bridge.choose(p,best)==out[3],"First token changed after restoration");
            raw.write(reinterpret_cast<const char*>(out),sizeof(out));
            break;
        }
"""
        + code[b:]
    )


def spec():
    return {
        "driver": checksum(SCRIPT),
        "source": digest(program()),
        "runner": x.stage().built(),
    }


def built(file=BUILD):
    doc = t.j.c.load(file, spec())
    if checksum(EXE) != doc["sha"] or EXE.with_suffix(".cpp").read_text() != program():
        raise ValueError("Changed decision recorder")
    return doc


def build():
    if BUILD.is_file():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = spec()
    src = EXE.with_suffix(".cpp")
    src.write_text(program())
    t.b.d.source.f.d.h.stage().z.RUNNER.build(src, EXE)
    t.j.c.save(BUILD, cfg, {"sha": checksum(EXE)}, built)


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Unknown recipient")
    return ROOT / (arm + ".json")


def engine(arm):
    return trial.prior if arm == BASE else trial


def deployment(arm):
    return f.g.before() if arm == BASE else f.deployment(arm)


def config(arm):
    return {
        "native": built(),
        "file": deployment(arm)[1],
        "input": digest(x.inputs()),
        "joint": x.config(e.BOTH),
        "original": read(engine(arm).marker(arm))["digest"],
    }


def choose(recipient, slot, gate):
    if slot not in range(-1, 23) or gate not in (0, 1):
        raise ValueError("Bad detector or output coordinate")
    return recipient[slot + 4] if gate and slot >= 0 else recipient[2]


def parse(raw, expected, repeats):
    count = len(expected) + len(repeats)
    sec, kib = t.b.STATS.unpack(raw[POINT.size * count :])
    data = list(POINT.iter_unpack(raw[: POINT.size * count]))
    if (
        not 0 < sec < 7200
        or not 1 < kib < 128 * 2**20
        or data[len(expected) :] != [data[i] for i in repeats]
    ):
        raise ValueError("Non-reproducible crossing")
    rows = data[: len(expected)]
    for r, token in zip(rows, expected, strict=True):
        if (
            any(not 0 <= v < 131072 for v in r[2:])
            or choose(r, r[0], r[1]) != r[3]
            or r[3] != token
        ):
            raise ValueError("Unreproducible natural decision")
    return rows


def checked(arm, file=None):
    p = marker(arm)
    doc = t.j.c.load(file or p, config(arm))
    raw = p.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed decision trace")
    expected = [tokens[0] for tokens, _ in engine(arm).checked(arm)[0]]
    return parse(raw.read_bytes(), expected, REPEATS)


def run(arm):
    p = marker(arm)
    if p.exists():
        return checked(arm)
    cfg = config(arm)
    n, ref, files, _ = deployment(arm)
    seq = x.inputs()
    verify = t.t.c.tr.r.t.a.verify
    verify(ref, files)
    tmp, sec = t.t.execute(
        n, files, seq + [seq[i] for i in REPEATS], EXE, p, e.path(e.BOTH)
    )
    verify(ref, files)
    tmp.replace(p.with_suffix(".bin"))
    t.j.c.save(
        p,
        cfg,
        {"sha": checksum(p.with_suffix(".bin")), "seconds": sec},
        lambda file: checked(arm, file),
    )
    print("Restored all opening choices", arm, x.N, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "drift-gate-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (x.BUILD,),
    )
    for arm in ARMS:
        yield Work(
            "drift-gate-" + arm,
            marker(arm),
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            (BUILD, engine(arm).marker(arm), trial.marker(f.ALL)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
