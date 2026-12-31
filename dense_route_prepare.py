"""Prepare an otherwise identical Joint donor and a native layer-2 recorder."""

import sys
from pathlib import Path

import dense_count_cross_trial as runner
import dense_input_site as site
from binding_portable import checksum
from width_study import read

ROOT = site.ROOT / "boundary"
SCRIPT = Path(__file__)
CPP = SCRIPT.with_name("dense_route_boundary.cpp")
EXE = ROOT / "resolve"
BUILD = ROOT / "built.json"
FILES = ROOT / "donors.json"
WIDTHS = site.WIDTHS
c = site.c


def recipe():
    return {
        "builder": checksum(SCRIPT),
        "program": checksum(CPP),
        "runner": checksum(Path(runner.__file__)),
        "compiler": checksum(Path(c.trace.v.runner.BUILD.__file__)),
    }


def built(file=BUILD):
    doc = c.load(file, recipe())
    if doc != {"executable": checksum(EXE)}:
        raise ValueError("Changed probe")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = recipe()
    c.trace.v.runner.BUILD.build(CPP, EXE)
    c.save(BUILD, cfg, {"executable": checksum(EXE)}, built)


def donor(w):
    if w not in WIDTHS:
        raise ValueError("Unrecognized base")
    return ROOT / (w + "-donor.gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "layer": site.LAYER,
        "inputs": read(site.DONE)["digest"],
        "reference": read(site.j.DONE)["digest"],
    }


def checked(file=FILES):
    value = c.load(file, config())
    known = site.checked()
    for w in WIDTHS:
        same = known[site.key(w, site.RESTORE)]
        if (
            value[w] != checksum(donor(w))
            or donor(w).stat().st_size != site.files(w, site.RESTORE)[1].stat().st_size
            or value[w] in {d["adapter"] for d in known.values()}
            or not same["bytes"]
        ):
            raise ValueError("Wrong donor identity")
    return value


def export():
    if FILES.exists():
        return checked()
    import bit_tensors

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    site.checked(verify=True)
    gg = bit_tensors.library()
    j = site.j
    left, right = site.cap.p.f.names(site.LAYER)
    hashes = {}
    for w in WIDTHS:
        base = site.files(w, site.RESTORE)[1]
        original = j.load(gg, base)
        search = j.load(gg, j.files(w, j.RESTORE)[1])
        if original[right].tobytes() != search[right].tobytes():
            raise ValueError("Different output factors")
        hashes[w] = site.e.write(gg, base, donor(w), {left: search[left]})
        after = j.load(gg, donor(w))
        if [k for k in original if original[k].tobytes() != after[k].tobytes()] != [
            left
        ]:
            raise ValueError("Additional tensors changed")
    c.save(FILES, cfg, hashes, checked)
    print("Verified single-site donors", flush=True)


def jobs():
    from campaign import Work

    prefix = ("flock", ".local/action-fit.lock")
    yield Work(
        "boundary-build",
        BUILD,
        (*prefix, "python3", "-B", SCRIPT.name, "build"),
        (site.DONE,),
    )
    yield Work(
        "boundary-donors",
        FILES,
        (*prefix, "./run-block-cut", "--route-donors"),
        (site.DONE, site.j.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"build": build, "export": export}[sys.argv[1]]()
