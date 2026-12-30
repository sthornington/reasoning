"""Map layer effects on a crossed stop-or-fetch decision in native inference."""

import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import dense_finish_cases as u
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, a, f, c, n = u.t, u.a, u.f, u.c, u.n
ROOT = u.ROOT / "mapping"
READY = ROOT / "build.json"
SRC, EXE = ROOT / "patch.cpp", ROOT / "patch"
SITES = f.f.SITES
ALL = (1 << len(SITES)) - 1
FULL, EDIT = "original", "dual"
STAT = struct.Struct("<6f")
ROW = 3072 * 4
STEP = 53 * ROW + STAT.size


def source():
    src = n.code()

    def change(key, value):
        nonlocal src
        if src.count(key) != 1:
            raise ValueError("Review sampler change")
        src = src.replace(key, value)

    change("int step=0,n=0;", "int step=0,n=0,mask=0;")
    change("&& t->ne[0]==4;", "&& (t->ne[0]==4 || t->ne[0]==8);")
    change("int count=4*(tap.layers", "int count=int(t->ne[0])*(tap.layers")
    change(
        "ggml_backend_tensor_set(t,tap.features",
        "if(tap.mask & (1 << tap.step)) ggml_backend_tensor_set(t,tap.features",
    )
    change(
        "        int n;",
        """        if (j && j%48==0 && state.src.is_open()) {
            check(state.src.peek()==EOF,"Excess donor coordinates");
            state.src.clear(); state.src.seekg(0);
        }
        check(bool(std::cin>>state.mask) && state.mask>=0 && state.mask<=65535, "Invalid mask");
        int n;""",
    )
    change("if (k != yes && k != no && p[k] > p[best])", "if (p[k] > p[best])")
    change(
        "p[yes], p[no], float(best), p[best]",
        "p[yes], p[no], p[19267], p[1488], float(best), p[best]",
    )
    return src


def setup():
    return {
        "source": digest(source()),
        "driver": checksum(Path(__file__)),
        "cases": read(u.ENCODED)["digest"],
        "sites": list(SITES),
    }


def built(file=READY):
    data = c.load(file, setup())
    if data["binary"] != checksum(EXE) or SRC.read_text() != source():
        raise ValueError("Changed observer")
    return data


def build():
    if READY.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    u.checked()
    SRC.write_text(source())
    c.trace.v.runner.BUILD.build(SRC, EXE)
    c.save(READY, setup(), {"binary": checksum(EXE)}, built)


def path(k, split):
    if k not in a.LAYOUTS or split not in u.SPLITS or (split == u.FIND and k != a.WIDE):
        raise ValueError("Unregistered discovery")
    return ROOT / (k + "-" + split + ".json")


def single(layer):
    return 1 << SITES.index(layer)


def validate(rows):
    if len(rows) != u.N:
        raise ValueError("Missing histories")
    for z in rows:
        if (
            len(z) != 6
            or not all(map(math.isfinite, z))
            or z[4] != int(z[4])
            or not 0 <= z[4] < 131072
            or z[5] < max(z[:4])
        ):
            raise ValueError("Wrong scores")
        for key, val in zip(("YES", "NO", "FACT", "WEB"), z[:4], strict=True):
            token = n.TOKENS[key]
            if (token == z[4] and val != z[5]) or (token < z[4] and val == z[5]):
                raise ValueError("Inconsistent top token")
    return rows


def contrasts(scores):
    validate(scores)

    def choice(i):
        x = scores[i]
        return max(x[:2]) - max(x[2:4])

    return [
        mean((1 if i % 4 in (0, 3) else -1) * choice(i) * 2 for i in range(j, j + 8))
        for j in range(0, u.N, 8)
    ]


def effects(traces):
    before = contrasts(traces[EDIT])
    return {
        site: [x - y for x, y in zip(contrasts(traces[str(site)]), before, strict=True)]
        for site in SITES
        if str(site) in traces
    }


def select(eff):
    if tuple(eff) != SITES or any(len(x) != 6 for x in eff.values()):
        raise ValueError("Need complete discovery")
    strong = max(eff, key=lambda j: mean(eff[j]))
    weak = min((j for j in eff if j != strong), key=lambda j: abs(mean(eff[j])))
    low = min((j for j in eff if j not in (strong, weak)), key=lambda j: mean(eff[j]))
    return strong, weak, low


def frozen():
    return select(effects(checked(a.WIDE, u.FIND)))


def config(k, split):
    path(k, split)
    search = split == u.FIND
    return {
        "build": read(READY)["digest"],
        "layout": k,
        "split": split,
        "model": a.config(k, a.OFF)["model"],
        "fit": read(f.marker(k))["digest"],
        "donor": f.config(k)["starting"],
        "recipient": f.checked(k)["models"][EDIT],
        "layers": list(SITES if search else frozen()),
        "discovery": None if search else read(path(a.WIDE, u.FIND))["digest"],
    }


def checked(k, split, file=None):
    cfg = config(k, split)
    doc = c.load(file or path(k, split), cfg)
    if set(doc) != {FULL, EDIT, *map(str, cfg["layers"])}:
        raise ValueError("Incomplete panel")
    for scores in doc.values():
        validate(scores)
    return doc


def capture(k, ids, adapter, folder, name, masks=(0,), src=None, dump=None):
    if (
        len(ids) != u.N
        or not 0 < len(masks) <= 21
        or (src is None and any(masks))
        or any(m < 0 or m > ALL for m in masks)
    ):
        raise ValueError("Invalid experiment")
    raw = folder / (name + ".bin")
    payload = (
        str(len(ids) * len(masks))
        + "\n"
        + "".join(
            " ".join(map(str, [mask, len(z), *z])) + "\n" for mask in masks for z in ids
        )
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    log = folder / (name + ".log")
    with log.open("wb") as fp:
        proc = subprocess.run(
            [EXE, a.p.paths(k)[0], adapter, raw, "4", src or "-", dump or "-"],
            check=False,
            text=True,
            input=payload,
            env=env,
            stderr=fp,
        )
    if proc.returncode or b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        print(log.read_text(errors="replace")[-520:], flush=True)
        raise ValueError("Native sampler failed")
    if raw.stat().st_size != u.N * len(masks) * STEP:
        raise ValueError("Incomplete native capture")
    if dump:
        size = (
            sum(
                f.rank(k, j) * (1 if j == 25 else len(row))
                for row in ids
                for j in SITES
            )
            * 4
        )
        if dump.stat().st_size != size:
            raise ValueError("Incomplete coordinates")
    return raw


def scores(raw, block=0):
    out = []
    with raw.open("rb") as fp:
        for i in range(u.N):
            fp.seek(((block * u.N + i) + 1) * STEP - STAT.size)
            out.append(list(STAT.unpack(fp.read(STAT.size))))
    return validate(out)


def same(raw, block, other, through=STEP):
    with raw.open("rb") as fp, other.open("rb") as ref:
        for i in range(u.N):
            fp.seek((block * u.N + i) * STEP)
            ref.seek(i * STEP)
            x = fp.read(through)
            if len(x) != through or x != ref.read(through):
                raise ValueError(f"Replay mismatch at block {block} case {i}")


def material(k, cfg):
    if (
        checksum(a.p.paths(k)[0]) != cfg["model"]
        or checksum(a.adapter(k)) != cfg["donor"]
        or checksum(f.path(k, EDIT)) != cfg["recipient"]
    ):
        raise ValueError("Inputs changed")
    built()


def run(k, split):
    dest = path(k, split)
    if dest.exists():
        return checked(k, split)
    cfg = config(k, split)
    ids = u.checked()[split]
    material(k, cfg)
    layers = cfg["layers"]
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        orig, changed = folder / "old", folder / "new"
        edited = f.path(k, EDIT)
        donor = capture(k, ids, a.adapter(k), folder, "donor", dump=orig)
        base = capture(k, ids, edited, folder, "recipient", dump=changed)
        same(donor, 0, base, ROW)
        self_run = capture(k, ids, edited, folder, "self", [ALL], changed)
        same(self_run, 0, base)
        masks = [ALL, *map(single, layers), 0]
        result = capture(k, ids, edited, folder, "patched", masks, orig)
        same(result, 0, donor)
        same(result, len(masks) - 1, base)
        doc = {FULL: scores(donor), EDIT: scores(base)}
        for j, layer in enumerate(layers, 1):
            same(result, j, base, (2 * layer + 1) * ROW)
            doc[str(layer)] = scores(result, j)
    material(k, cfg)
    c.save(dest, cfg, doc, lambda z: checked(k, split, z))
    print(
        "Verified",
        k,
        split,
        "sites and all replays",
        select(effects(doc)) if split == u.FIND else layers,
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*c.d.job().command[:-2], "dense_finish_probe.py")
    yield Work(
        "finish-inputs",
        u.ENCODED,
        ("./torch-run", "dense_finish_cases.py"),
        (f.marker(a.WIDE),),
    )
    yield Work("finish-build", READY, (*cmd, "build"), (u.ENCODED,))
    first = path(a.WIDE, u.FIND)
    for k, split in [(a.WIDE, u.FIND), *((k, u.REPEAT) for k in a.LAYOUTS)]:
        yield Work(
            "finish-" + split + "-" + k,
            path(k, split),
            (*cmd, k, split),
            (
                READY,
                f.marker(k),
                t.study.marker(k, t.st.RESET, t.v.TOOLS),
                *((first,) if split == u.REPEAT else ()),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            build()
        else:
            run(*sys.argv[1:])
