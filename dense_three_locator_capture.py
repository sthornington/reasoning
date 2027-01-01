"""Measure block 12 on independent command examples at the deployed width."""

import sys
from functools import cache
from pathlib import Path

import dense_three_direction as direction
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = direction.ROOT / "locations"
f = direction.f
runner = direction.diag.runner
t = direction.diag.t
source = f.source
N, TRAIN = 120, 96
REPEAT = (0, 47, 48, 95, 96, 119)
STRIDE = source.W * 4


def program(kind):
    if kind != runner.LOGIC:
        raise ValueError("Expected stored inputs")
    code = runner.program(kind)
    at = code.index("            best=bridge.choose(p,best);")
    stop = code.index("        check(bool(raw)", at)
    code = (
        code[:at]
        + """
            check(step==0 && bridge.mode==4 && bridge.scores.size()==size_t(n),"Wrong location probe");
            raw.write(reinterpret_cast<const char*>(bridge.locations.data()),n*width*sizeof(float));
            break;
        }
"""
        + code[stop:]
    )
    for before, after in (
        ("    int slot=-2;", "    int slot=-2; std::vector<float> locations;"),
        (
            "            for(size_t i=0;i<n;i+=width) {",
            "            if(depth==2) locations=a;\n            for(size_t i=0;i<n;i+=width) {",
        ),
        (
            "bridge.history.clear(); bridge.scores.clear();",
            "bridge.history.clear(); bridge.locations.clear(); bridge.scores.clear();",
        ),
        (
            "bridge.scores.size()==size_t(n)",
            "bridge.scores.size()==size_t(n) && bridge.locations.size()==size_t(n)*width",
        ),
    ):
        if code.count(before) != 1:
            raise ValueError("Unexpected key readout")
        code = code.replace(before, after)
    return code


backend = isolated(runner.base.base)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT, program
native = backend.native(runner.LOGIC)


@cache
def cases():
    rows = [
        r
        for i, r in enumerate(source.c.train())
        if r[2] in source.TAGS[2:] and (i < 96 or i % 4 == 0)
    ]
    commands = source.c.cmd
    prompts = source.c.s.checked()
    held = [
        r
        for r in commands.checked()[commands.N_TRAIN :]
        if r["kind"] in source.TAGS[2:]
    ]
    if (
        len(rows) != TRAIN
        or len(held) != N - TRAIN
        or any(r["name"] < 12 for r in held)
    ):
        raise ValueError("Changed training subjects")
    rows.extend((prompts[r["index"]][0], r["ids"], r["kind"]) for r in held)
    data = []
    for x, y, tag in rows:
        a, b = source.alignment(x, y, tag)[-2:]
        card = source.locate(x, y[2:5])
        if len(y) != 10 or len(x) >= 488 or len({card, a, b}) != 3:
            raise ValueError("Ambiguous command")
        data.append((x, (card, a, b)))
    if len({tuple(x) for x, _ in data}) != N:
        raise ValueError("Duplicate capture")
    return data


def marker(c):
    if c not in f.cap.CUTS:
        raise ValueError("Unknown physical cut")
    return ROOT / (c + ".json")


def config(c):
    direction.checked(c)
    return {
        "driver": checksum(SCRIPT),
        "runner": native.built(),
        "student": read(direction.marker(c))["digest"],
        "head": checksum(direction.head(c, direction.FIT)),
        "requests": digest(cases()),
        "cut": c,
        "repeat": list(REPEAT),
    }


def checked(c, file=None):
    dest = marker(c)
    doc = f.STORE.load(file or dest, config(c))
    path = dest.with_suffix(".bin")
    if checksum(path) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed capture")
    rows = cases()
    with path.open("rb") as raw:
        originals = {}
        for i, (seq, _) in enumerate(rows):
            n = len(seq) * STRIDE
            if i in REPEAT:
                originals[i] = raw.read(n)
            else:
                raw.seek(n, 1)
        for i in REPEAT:
            if raw.read(len(rows[i][0]) * STRIDE) != originals[i]:
                raise ValueError("Irreproducible location features")
        sec, kib = t.b.STATS.unpack(raw.read())
        if not 0 < sec < 7200 or not 1 < kib < 128 * 2**20:
            raise ValueError("Invalid runtime")
    return path


def run(c):
    cfg = config(c)
    dest = marker(c)
    seq = [[0, 0, *x] for x, _ in cases()]
    physical = direction.layout.trial.logic.physical.engine()
    with physical.active(c):
        n, ref, paths, _ = physical.deployment(c)
        verify = t.t.c.tr.r.t.a.verify
        verify(ref, paths)
        prepare_student([SCRIPT.name])
        tmp, sec = t.t.execute(
            n,
            paths,
            seq + [seq[i] for i in REPEAT],
            native.EXE,
            dest,
            direction.head(c, direction.FIT),
        )
        verify(ref, paths)
    tmp.replace(dest.with_suffix(".bin"))
    Path(str(tmp) + ".trace").replace(dest.with_suffix(".trace"))
    f.STORE.save(
        dest,
        cfg,
        {"sha": checksum(dest.with_suffix(".bin")), "seconds": sec},
        lambda file: checked(c, file),
    )
    print("Verified location features", c, N, flush=True)


def build_job():
    from campaign import Work

    return Work(
        "locator-build",
        native.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (runner.native(runner.LOGIC).BUILD,),
    )


def job(c):
    from campaign import Work

    return Work(
        "locator-capture-" + c,
        marker(c),
        (*f.cap.twin.job(f.cap.twin.CUTS[0]).command[:-2], SCRIPT.name, c),
        (native.BUILD, direction.marker(c)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
            print("Location probe compiled")
        else:
            run(sys.argv[1])
