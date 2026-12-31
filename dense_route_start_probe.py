"""Exchange only the first position after layer 2 between Joint and the fitted rows."""

import sys
from pathlib import Path

import dense_route_boundary as v
from binding_portable import checksum
from skills_probe import digest

p = v.p
ROOT = v.ROOT / "start"
SCRIPT = Path(__file__)
CPP, EXE, BUILD = ROOT / "first.cpp", ROOT / "first", ROOT / "built.json"
FIX, ONLY = "restored-start", "start-only"
# Two controls in the original binary layout become the two crossed conditions.
NAMES = (*v.ARMS[:6], FIX, ONLY, v.BACK)
SAME = (*v.ARMS[:6], v.BACK)


def source():
    text = p.CPP.read_text()
    for original, replacement in (
        ("Center, Shuffle", "Fixed, Initial"),
        ("{0,1,0,0,0,2,3,4,0}", "{0,1,0,0,0,2,2,0,0}"),
        ("V pre,base,donor,now,norm;", "V pre,base,donor,now,norm,fitted;"),
        (
            "if(s.arm==Reset) check",
            """if(s.arm==Fit) s.fitted=x;
        if(s.arm==Fixed || s.arm==Initial) {
            check(x==(s.arm==Fixed?s.fitted:s.base),"Recipient changed");
            auto &src=s.arm==Fixed?s.base:s.fitted;
            std::copy_n(src.begin(),s.dim,x.begin());
            ggml_backend_tensor_set(t,x.data(),0,s.dim*sizeof(float));
        }
        if(s.arm==Reset) check""",
        ),
    ):
        if text.count(original) != 1:
            raise ValueError("Native layout changed")
        text = text.replace(original, replacement)
    return text


def recipe():
    return {
        "driver": checksum(SCRIPT),
        "parent": p.recipe(),
        "source": digest(source()),
        "names": list(NAMES),
    }


def built(file=BUILD):
    doc = p.c.load(file, recipe())
    if CPP.read_text() != source() or doc != {"executable": checksum(EXE)}:
        raise ValueError("Changed executable or source")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = recipe()
    CPP.write_text(source())
    p.c.trace.v.runner.BUILD.build(CPP, EXE)
    p.c.save(BUILD, cfg, {"executable": checksum(EXE)}, built)


def marker(w):
    v.marker(w, v.ARCHIVE)
    return ROOT / (w + ".json")


def config(w):
    return {
        "build": built(),
        "driver": recipe(),
        "width": w,
        "archive": checksum(v.marker(w, v.ARCHIVE)),
    }


def cross(record, reference):
    data = dict(zip(NAMES, (record[k] for k in v.ARMS), strict=True))
    if any(data[k] != reference[k] for k in SAME):
        raise ValueError("Unchanged condition differs from archived run")
    fit, base = data[v.FIT], data[v.JOINT]
    for offset in (0, 4):
        end = offset + 4
        for name, first, later in ((FIX, base, fit), (ONLY, fit, base)):
            if data[name][offset:end] != [first[offset], *later[offset + 1 : end]]:
                raise ValueError("Incorrect first-position exchange")
    return data


def checked(w, file=None):
    dest = marker(w)
    doc = p.c.load(file or dest, config(w))
    meta, prior, _ = v.checked(w, v.ARCHIVE)
    path = dest.with_suffix(".bin")
    if not 0 < doc["seconds"] < 86400 or doc["sha256"] != checksum(path):
        raise ValueError("Changed start recording")
    values = v.decode(path, len(meta))
    data = [cross(z, r) for z, r in zip(values, prior, strict=True)]
    return meta, data, doc["seconds"]


def run(w):
    dest = marker(w)
    if dest.exists():
        return checked(w)
    cfg = config(w)
    entries, _ = v.inputs(v.ARCHIVE)
    files, extra = v.paths(w)
    tmp, seconds = p.runner.execute(
        w,
        files,
        entries + [entries[i] for i in v.repeats(len(entries))],
        EXE,
        dest,
        head=f"{v.DIMS[w]} ",
        extra=extra,
    )
    v.paths(w)
    final = dest.with_suffix(".bin")
    tmp.replace(final)
    p.c.save(
        dest,
        cfg,
        {"seconds": seconds, "sha256": checksum(final)},
        lambda f: checked(w, f),
    )
    print("Verified start exchange", w, len(entries), round(seconds, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "route-start-build",
        BUILD,
        ("flock", ".local/action-fit.lock", "python3", "-B", SCRIPT.name, "build"),
        (p.BUILD,),
    )
    for w in (v.a.NARROW, v.a.WIDE):
        yield Work(
            "route-start-" + w,
            marker(w),
            (*v.u.c.d.job().command[:-2], SCRIPT.name, w),
            (BUILD, p.BUILD, p.FILES, v.u.DONE, v.marker(w, v.ARCHIVE)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build() if sys.argv[1] == "build" else run(sys.argv[1])
