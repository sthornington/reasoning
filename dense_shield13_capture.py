"""Capture the actual inputs to the layer shared by Dual and its one-site repair."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_finish_trial as tr
import dense_holdout as h
from binding_portable import checksum
from skills_probe import digest
from width_study import read

e, p, a, u, c = tr.edit, tr.p, tr.a, tr.u, tr.c
SITE = 13
ROOT = e.ROOT / "selective"
DATA = ROOT / "games.json"
READY = ROOT / "build.json"
SRC, EXE = ROOT / "input.cpp", ROOT / "input"
GAMES = ((910417, ("FLR", "UVW")), (971413, ("CEP", "XGZ")))
NUM = 92
N = 768 + 2 * NUM + u.N
REPEATS = tuple(range(0, N, 64))


def requests():
    ps = h.live.pr
    excluded = set(
        ps.prompts([], h.panel(tuple(read(h.SEAL)["registration"]["seeds"]))[1])
    )
    excluded.update(ps.prompts([], h.live.layouts()))
    excluded.update(ps.prompts([], h.repeat.panel()[1]))
    groups = []
    for seed, letters in GAMES:
        _, games = h.repeat.build_panel(seed, letters, "shield")
        group = ps.prompts([], games)
        if (
            len(group) != NUM
            or len(set(group) - excluded) != NUM
            or {x.count("lit lamp") for _, x in group} != {0, 1, 2}
        ):
            raise ValueError("Repeated or missing game")
        excluded.update(group)
        groups.extend(group)
    return groups


def game_config():
    return {
        "driver": checksum(Path(__file__)),
        "prompts": digest(requests()),
        "encoder": checksum(Path(h.live.pr.__file__)),
    }


def games(file=DATA):
    data = c.load(file, game_config())
    if (
        len(data) != 2 * NUM
        or len(set(map(tuple, data))) != len(data)
        or any(not 8 <= len(x) <= 512 or x[-1] != 34 for x in data)
    ):
        raise ValueError("Invalid game histories")
    return data


def prepare():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        h.live.LAB / h.live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    data = h.live.pr.tokenize(tok, requests())["deliberating"]
    ROOT.mkdir(exist_ok=True, parents=True)
    if DATA.exists():
        if data != games():
            raise ValueError("Changed histories")
    else:
        c.save(DATA, game_config(), data, games)
    print("Verified", len(data), "new play contexts", flush=True)


def source():
    code = p.source()

    def replace(k, v):
        nonlocal code
        if code.count(k) != 1:
            raise ValueError("Review observer")
        code = code.replace(k, v)

    replace(
        "struct Capture {",
        """struct Capture {
    int width=0,observed=0;
    std::array<int,6> keep;
    std::vector<float> inputs;""",
    )
    replace(
        '    if (ask) return match || projected || !std::strcmp(t->name, "result_norm");',
        """    bool selected=!std::strcmp(t->name,"ffn_swiglu-13");
    if (ask) return selected || match || projected || !std::strcmp(t->name, "result_norm");
    if (selected) {
        check(s==27 && !tap.observed++ && t->type==GGML_TYPE_F32 &&
            ggml_nelements(t)==tap.n*tap.width && t->ne[0]==tap.width && ggml_is_contiguous(t),"Invalid site");
        tap.inputs.resize(tap.width*6);
        for(int j=0;j<6;j++) {
            int d=tap.width;
            ggml_backend_tensor_get(t,tap.inputs.data()+j*d,tap.keep[j]*d*sizeof(float),d*sizeof(float));
        }
        for(auto x:tap.inputs) check(std::isfinite(x),"Invalid input");
        return true;
    }""",
    )
    replace(
        "    int count;",
        """    check(bool(std::cin>>state.width) && (state.width==8448 || state.width==5888),"Bad width");
    int count;""",
    )
    replace(
        "        state.count = 0;",
        """        state.observed=0;
        state.keep[0]=n-1;
        int prev=-1;
        for(int j=1;j<6;j++){
            check(bool(std::cin>>state.keep[j]) && state.keep[j]>prev && state.keep[j]<n-1,"Bad position");
            prev=state.keep[j];
        }
        state.count = 0;""",
    )
    replace(
        "        raw.write(reinterpret_cast<const char *>(state.last.data()), sizeof(state.last));",
        """        check(state.observed==1,"Missing selected input");
        raw.write(reinterpret_cast<const char *>(state.inputs.data()),state.inputs.size()*sizeof(float));""",
    )
    replace(
        "        raw.write(reinterpret_cast<const char *>(state.values.data()), dim * sizeof(float));",
        "",
    )
    return code


def cases():
    ids = [*c.d.inputs(), *games(), *u.checked()[u.REPEAT]]
    if len(ids) != N or len(set(map(tuple, ids))) != N:
        raise ValueError("Repeated native input")
    return list(zip(ids, a.wide.positions(list(map(len, ids))), strict=True))


def setup():
    return {
        "program": checksum(Path(__file__)),
        "source": digest(source()),
        "cases": digest(cases()),
        "site": SITE,
        "probe": read(p.READY)["digest"],
    }


def built(file=READY):
    cfg = c.load(file, setup())
    if checksum(EXE) != cfg["sha"] or SRC.read_text() != source():
        raise ValueError("Sampler changed")
    return cfg


def build():
    if READY.exists():
        return built()
    SRC.write_text(source())
    c.trace.v.runner.BUILD.build(SRC, EXE)
    c.save(READY, setup(), {"sha": checksum(EXE)}, built)


def marker(k):
    a.sizes(k)
    return ROOT / (k + ".json")


def config(k):
    return {
        "build": read(READY)["digest"],
        "layout": k,
        "site": SITE,
        "model": read(p.path(k, u.REPEAT))["config"]["model"],
        "adapter": read(p.path(k, u.REPEAT))["config"]["recipient"],
        "reference": read(p.path(k, u.REPEAT))["digest"],
    }


def checked(k, file=None):
    doc = c.load(file or marker(k), config(k))
    data = marker(k).with_suffix(".bin")
    if (
        data.stat().st_size != N * 6 * a.sizes(k) * 4
        or checksum(data) != doc["features"]
    ):
        raise ValueError("Missing features")
    return doc


def split(src, out, width, ref):
    step = width * 4 * 6
    first = {}
    for j in range(N + len(REPEATS)):
        raw = src.read(step)
        record = src.read(p.STAT.size)
        if len(raw) != step or len(record) != p.STAT.size:
            raise ValueError("Truncated capture")
        if j < N:
            if j in REPEATS:
                first[j] = (raw, record)
            if j >= N - u.N and list(p.STAT.unpack(record)) != ref[j - (N - u.N)]:
                raise ValueError("New observer changed scores")
            out.write(raw)
        elif first[REPEATS[j - N]] != (raw, record):
            raise ValueError("Capture replay changed")
    if src.read(1):
        raise ValueError("Extra observation")


def run(k):
    dest = marker(k)
    if dest.exists():
        return checked(k)
    cfg = config(k)
    ids = cases()
    width = a.sizes(k)
    full = ids + [ids[j] for j in REPEATS]
    payload = f"{width} {len(full)}\n" + "".join(
        " ".join(map(str, [0, len(x), *x, *z])) + "\n" for x, z in full
    )
    ref = p.checked(k, u.REPEAT)[p.EDIT]
    model = a.p.paths(k)[0]
    adapter = p.f.path(k, p.EDIT)

    def verify():
        built()
        if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Changed model")

    verify()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    log = dest.with_suffix(".log")
    with TemporaryDirectory(dir=ROOT) as tmp:
        raw = Path(tmp) / "all"
        out = Path(tmp) / "features"
        with log.open("wb") as fp:
            subprocess.run(
                [EXE, model, adapter, raw, "4", "-", "-"],
                input=payload,
                env=env,
                text=True,
                stderr=fp,
                check=True,
            )
        if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
            raise ValueError("Missing offload")
        verify()
        with raw.open("rb") as x, out.open("wb") as y:
            split(x, y, width, ref)
        out.replace(dest.with_suffix(".bin"))
    c.save(
        dest,
        cfg,
        {"features": checksum(dest.with_suffix(".bin"))},
        lambda z: checked(k, z),
    )
    print(
        "Verified",
        k,
        N,
        "histories",
        len(REPEATS),
        "repeats",
        len(ref),
        "references",
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*c.d.job().command[:-2], "dense_shield13_capture.py")
    yield Work(
        "shield-games",
        DATA,
        ("./torch-run", "dense_shield13_capture.py", "prepare"),
        (h.SEAL,),
    )
    yield Work("shield-compile", READY, (*cmd, "build"), (DATA, p.READY))
    for k in a.LAYOUTS:
        yield Work("shield-features-" + k, marker(k), (*cmd, k), (READY, e.marker(k)))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        arg = sys.argv[1]
        if arg == "prepare":
            prepare()
        elif arg == "build":
            build()
        else:
            run(arg)
