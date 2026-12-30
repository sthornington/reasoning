"""Static per-system attention state, with question-independent cross-width swaps."""

import struct
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import dense_fresh as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p, b, c, live = f.p, f.b, f.c, f.live
ROOT = p.ROOT / "system"
INC = Path(__file__).with_suffix(".inc")
EXE, READY = ROOT / "system", ROOT / "built.json"
LENS = (139, 134, 165)
LAYOUTS = f.LAYOUTS
WIDE, CONDITIONAL, LOCAL = LAYOUTS
SELF, DONOR, KEYS, VALUES, FIRST, REST = (
    "self",
    "donor",
    "keys",
    "values",
    "first",
    "rest",
)
PARTS = (KEYS, VALUES, FIRST, REST)
RAW, RESET = "raw", "reset"


def source():
    code = "#include <fstream>\n#include <string>\n" + p.CPP.read_text()

    def replace(a, z):
        nonlocal code
        if code.count(a) != 1:
            raise ValueError("Inspect changed inference code")
        code = code.replace(a, z)

    replace(
        "struct Decoder {",
        INC.read_text() + "\nstruct Decoder {\n    SystemBank &bank;",
    )
    replace(
        "for(int j=0;j<int(p.size());j++) add(i,j,p[j]",
        "for(int j=bank.install(ctx,i,p);j<int(p.size());j++) add(i,j,p[j]",
    )
    replace(
        'require(argc==3,"Expected model and adapter");',
        'require(argc==5 || argc==6,"Expected model, adapter, mode and state");',
    )
    replace(
        "    Decoder d{ctx,batch,vocab,{},{}};",
        """    SystemBank bank;
    Decoder d{bank,ctx,batch,vocab,{},{}};
    std::string mode=argv[3];
    if(mode=="extract" && argc==5) {
        bank.extract(d,argv[4]);
    } else if(mode=="measure" && argc==6) {
        bank.load(ctx,argv[4]);
        bank.measure(d,argv[5]);
    } else {
    require(mode=="play" && argc==5 && std::string(argv[4])!="-","Unknown mode");
    bank.load(ctx,argv[4]);""",
    )
    replace(
        "    llama_batch_ext_free(batch);", "    }\n    llama_batch_ext_free(batch);"
    )
    return code


def runtime():
    return {
        "driver": checksum(Path(__file__)),
        "source": digest(source()),
        "runtime": p.runtime(),
    }


def built(file=READY):
    rec = c.load(file, runtime())
    if rec != {"binary": checksum(EXE)}:
        raise ValueError("Changed binary")
    return rec


def build():
    if READY.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(source())
    p.p.BUILD.build(cpp, EXE)
    if (
        subprocess.check_output([str(EXE)], env=p.env(), text=True)
        != "Policy checked\n"
    ):
        raise ValueError("Controller")
    c.save(READY, runtime(), {"binary": checksum(EXE)}, built)


def boundary(seq):
    stop = seq.index(18) + 2
    if seq[:2] != [1, 17] or seq[stop - 2 : stop] != [18, 3] or stop >= len(seq):
        raise ValueError("Expected a complete system template")
    return tuple(seq[:stop])


@lru_cache(maxsize=1)
def cases():
    ids = c.d.inputs()
    prior = p.h.dataset()[0][2]
    question, tool = boundary(ids[0]), boundary(ids[384])
    game = boundary(next(v for (s, _), v in prior.items() if s == live.GAME))
    sections = question, tool, game
    if tuple(map(len, sections)) != LENS:
        raise ValueError("Unexpected boundary")
    for j, x in enumerate(ids):
        if boundary(x) != (tool if 384 <= j < 512 or j >= 704 else question):
            raise ValueError("Calibration mismatch")
    for (s, _), x in prior.items():
        if boundary(x) != {live.GAME: game, live.DIRECT: question}[s]:
            raise ValueError("Panel mismatch")
    return sections, ids[512:]


def lines(seqs):
    return "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in seqs)


def files(k):
    src = b.source(b.DUAL)
    paths = b.t.a.p.paths(k)[0], src.adapter(k, b.DUAL)
    cfg = read(f.reference(k, b.DUAL))["config"]
    return paths, {key: cfg[key] for key in ("model", "adapter")}


def verify(k):
    paths, models = files(k)
    if [checksum(x) for x in paths] != list(models.values()):
        raise ValueError("Deployment changed")
    return paths


def command(paths):
    return [str(EXE), *map(str, paths)]


def call(paths, args, ids, log):
    with log.open("w") as err:
        out = subprocess.run(
            command(paths) + list(map(str, args)),
            input=lines(ids),
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            env=p.env(),
            check=True,
        )
    text = log.read_text(errors="replace")
    if out.stdout != "VERIFIED\n" or "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Incomplete native test")
    return p.budgets(text, b.DUAL, adapter=True)


def marker(k):
    if k not in LAYOUTS:
        raise ValueError("Unknown deployment")
    return ROOT / (k + "-states.json")


def state(k, mode):
    marker(k)
    if mode == DONOR:
        return state(WIDE, SELF)
    if mode == RESET:
        return state(k, SELF)
    if mode not in (SELF, *PARTS) or (k == WIDE and mode != SELF):
        raise ValueError("Unknown intervention")
    return ROOT / (k + "-" + mode + ".bin")


def split(raw, sections):
    """Yield absolute byte ranges of vectors in the pinned GGML sequence format."""
    pos = 0

    def unpack(fmt):
        nonlocal pos
        values = struct.unpack_from("<" + fmt, raw, pos)
        pos += struct.calcsize("<" + fmt)
        return values

    for tokens in sections:
        n = len(tokens)
        if unpack("i") != (n,) or unpack(f"{n}i") != tuple(tokens):
            raise ValueError("Changed prefix")
        (size,) = unpack("i")
        end = pos + size
        if end > len(raw) or unpack("4I") != (0xAF143CD8, 0, 12, n):
            raise ValueError("Invalid sequence header")
        if any(unpack("3i") != (j, 1, 0) for j in range(n)):
            raise ValueError("Changed cache positions")
        transposed, depth, _, _ = unpack("4I")
        if transposed or depth != 26:
            raise ValueError("Unsupported cache organization")
        for group in (KEYS, VALUES):
            for layer in range(26):
                dtype, step = unpack("iQ")
                if dtype != 1 or step <= 0 or step % 2:
                    raise ValueError("Not contiguous half precision")
                yield group, layer, pos, pos + step, pos + n * step
                pos += n * step
        if unpack("11I") != (0,) * 11 or pos != end:
            raise ValueError("Extra streams")
    if pos != len(raw):
        raise ValueError("Unexpected trailing bytes")


def replace_vectors(base, donor, spans, mode):
    out = bytearray(base)
    if mode not in PARTS or len(base) != len(donor):
        raise ValueError("Bad transplant")
    for group, _, lo, mid, hi in spans:
        if mode in (KEYS, VALUES) and mode != group:
            continue
        if mode == FIRST:
            hi = mid
        if mode == REST:
            lo = mid
        out[lo:hi] = donor[lo:hi]
    return bytes(out)


def combinations(base, donor, sections):
    spans = list(split(base, sections))
    if spans != list(split(donor, sections)):
        raise ValueError("Different KV layouts")
    pieces = {SELF: base, DONOR: donor}
    for mode in PARTS:
        pieces[mode] = replace_vectors(base, donor, spans, mode)
    for a, z in ((KEYS, VALUES), (FIRST, REST)):
        if (
            replace_vectors(pieces[a], donor, spans, z) != donor
            or replace_vectors(pieces[z], base, spans, z) != base
        ):
            raise ValueError("Failed reconstruction or inverse")
    if len(set(pieces.values())) != len(pieces):
        raise ValueError("Null intervention")
    return pieces


def config(k):
    return {
        "runtime": runtime(),
        "native": built(),
        "models": files(k)[1],
        "prefix": digest(cases()[0]),
        "donor": None if k == WIDE else read(marker(WIDE))["digest"],
    }


def inspect(k):
    base = state(k, SELF).read_bytes()
    if k == WIDE:
        if len(list(split(base, cases()[0]))) != 156:
            raise ValueError("Missing layers")
        pieces = {SELF: base}
    else:
        pieces = combinations(base, state(WIDE, SELF).read_bytes(), cases()[0])
    records = {}
    for mode, raw in pieces.items():
        dest = state(k, mode)
        if dest.read_bytes() != raw:
            raise ValueError("Edited cache changed")
        records[mode] = checksum(dest)
    return {"states": records, "bytes": len(base)}


def checked(k, path=None):
    doc = c.load(path or marker(k), config(k))
    if doc != inspect(k):
        raise ValueError("State mismatch")
    return doc


def extract(k):
    dest = marker(k)
    if dest.exists():
        return checked(k)
    cfg = config(k)
    paths = verify(k)
    sections, _ = cases()
    out = state(k, SELF)
    tmp = out.with_suffix(".partial")
    call(paths, ("extract", tmp), sections, dest.with_suffix(".log"))
    if k != WIDE:
        checked(WIDE)
        pieces = combinations(
            tmp.read_bytes(), state(WIDE, SELF).read_bytes(), sections
        )
        for m in PARTS:
            state(k, m).write_bytes(pieces[m])
    else:
        list(split(tmp.read_bytes(), sections))
    tmp.replace(out)
    info = inspect(k)
    if paths != verify(k) or cfg != config(k):
        raise ValueError("Changed during capture")
    c.save(dest, cfg, info, lambda file: checked(k, file))
    print("Verified static states", k, info["bytes"], flush=True)


def jobs():
    from campaign import Work

    base = (*c.d.job().command[:-2], "dense_system.py")
    yield Work("system-kv-build", READY, (*base, "build"), (p.READY,))
    for k in LAYOUTS:
        earlier = () if k == WIDE else (marker(WIDE),)
        yield Work(
            "system-kv-" + k,
            marker(k),
            (*base, k),
            (READY, f.reference(k, b.DUAL), *earlier),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            extract(sys.argv[1])
