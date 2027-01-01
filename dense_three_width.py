"""Run the fresh size controls through the single-prompt bridge runtime."""

import sys
from pathlib import Path

import dense_three_bridge as b
from binding_portable import checksum
from skills_probe import digest

c, j = b.confirm, b.j
SCRIPT = Path(__file__)
ROOT = b.ROOT / "sizes"
BUILD = ROOT / "build.json"
EXE = ROOT / "control"
ORDER = (b.PAD, c.MIDDLE, c.t.REF, b.RESET)


def program():
    text = b.CPP.read_text()
    if (
        text.count("t->ne[0]==hidden") != 1
        or text.count("ggml_nelements(t)-hidden") != 1
    ):
        raise ValueError("Changed activation taps")
    # The connection is zero. Keep the same four accesses, with the correct row stride.
    return text.replace("t->ne[0]==hidden", "t->ne[0]>=hidden").replace(
        "ggml_nelements(t)-hidden", "ggml_nelements(t)-t->ne[0]"
    )


def spec():
    return {
        "runner": b.built(),
        "driver": checksum(SCRIPT),
        "program": digest(program()),
    }


def built(file=BUILD):
    sha = j.c.load(file, spec())
    if EXE.with_suffix(".cpp").read_text() != program() or sha != checksum(EXE):
        raise ValueError("Changed single-request controls")
    return sha


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(program())
    b.d.source.f.d.h.stage().z.RUNNER.build(cpp, EXE)
    j.c.save(BUILD, spec(), checksum(EXE), built)


def marker(name):
    if name not in ORDER:
        raise ValueError("Unknown size")
    return ROOT / (name + ".json")


def weights(name):
    marker(name)
    return c.deployment(c.c.BASE if name in (b.PAD, b.RESET) else name)


def config(name):
    return {
        "binary": built(),
        "weights": weights(name)[1],
        "control": b.config(b.FRESH, b.PAD),
        "name": name,
    }


def checked(name, file=None):
    path = marker(name)
    doc = j.c.load(file or path, config(name))
    raw = path.with_suffix(".bin")
    if doc["sha"] != checksum(raw) or not 0 < doc["seconds"] < 3600:
        raise ValueError("Changed control")
    values = b.parse(raw.read_bytes(), len(b.inputs(b.FRESH)))
    if name in (b.PAD, b.RESET) and values[0] != b.checked(b.FRESH, b.PAD)[0]:
        raise ValueError("Native original changed")
    return values


def run(name):
    path = marker(name)
    if path.exists():
        return checked(name)
    cfg = config(name)
    size, ref, files = weights(name)
    verify = b.g.tr.r.t.a.verify
    verify(ref, files)
    seq = b.inputs(b.FRESH)
    tmp, sec = b.d.source.f.v.c.base.native.execute(
        size,
        files,
        seq + [seq[i] for i in b.d.source.repeats(len(seq))],
        EXE,
        path,
        extra=(b.vector(b.PAD),),
    )
    verify(ref, files)
    doc = {"seconds": sec, "sha": checksum(tmp)}
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda file: checked(name, file))
    print("Verified comparison", name, len(seq), round(sec, 1), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "bridge-width-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (b.BUILD,),
    )
    deps = [
        BUILD,
        b.marker(b.FRESH, b.RESET),
        c.study().student().marker(c.c.RESET, c.t.DIRECT),
    ]
    for name in ORDER:
        path = marker(name)
        yield Work(
            "bridge-width-" + name,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, name),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
