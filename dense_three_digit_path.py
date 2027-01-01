"""Restore deleted attention and FFN updates on crossed evidence digits."""

import math
import struct
import sys
from functools import cache
from itertools import groupby
from pathlib import Path

import dense_three_route_trace as tr
from binding_portable import checksum
from skills_probe import digest
from width_study import read

d, t, f, b, j = tr.d, tr.t, tr.f, tr.b, tr.j
SCRIPT = Path(__file__)
ROOT = tr.ROOT / "card"
EXE, BUILD = ROOT / "paths", ROOT / "native.json"
LINKS = (17, 20, 21)
SLOTS = (14, 16, 17)
DIGIT = 1048
MODES = {
    "cut": 0,
    "full": 63,
    "attention": 21,
    "ffn": 42,
    "a17": 1,
    "a20": 4,
    "a21": 16,
    "b17": 3,
    "b20": 12,
    "b21": 48,
    "minus17": 60,
    "minus20": 51,
    "minus21": 15,
}
BASE, TRAIN, OTHER, RESET = STAGES = ("reference", "train", "other", "restore")
SCORE = struct.Struct("<i11f")


def program():
    text = d.program(4)

    def change(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Changed upstream decoder")
        text = text.replace(old, new)

    change("    int stage=0;", "    int stage=0, mask=0, seen=0, length=0;")
    sites = [f'"{part}-{k}"' for k in SLOTS for part in ("kqv_out", "ffn_swiglu")]
    change(
        "    if(ask) return read || feature || write;",
        """
    static constexpr const char *sites[]={"""
        + ",".join(sites)
        + """};
    for(int i=0;i<6;i++) if(!std::strcmp(sites[i],t->name)) {
        if(ask) return true;
        auto &state=*static_cast<Bridge*>(data);
        check(state.stage==1 && state.seen==(1<<i)-1 &&
              ggml_is_contiguous(t) && t->type==GGML_TYPE_F32 &&
              t->ne[0]>0 && ggml_nelements(t)==t->ne[0]*state.length,"Path hook mismatch");
        if(!(state.mask & (1<<i))) ggml_backend_tensor_memset(t,0,0,ggml_nbytes(t));
        state.seen|=1<<i;
        return true;
    }
    if(ask) return read || feature || write;""",
    )
    change("rows<=2200", "rows<=8000")
    change(
        "        llama_memory_clear",
        """
        check(bool(std::cin>>bridge.mask) && bridge.mask>=0 && bridge.mask<128,"Invalid mask");
        bridge.length=--n;
        bridge.seen=0;
        llama_memory_clear""",
    )
    change("bridge.stage==3", "bridge.stage==3 && bridge.seen==63")
    change(
        "        float data[]={bridge.rms,p[2],other};",
        """
        const int top=std::max_element(p,p+vocab)-p;
        raw.write(reinterpret_cast<const char*>(&top),sizeof(top));
        float data[11]={p[top]};
        std::copy_n(p+1048,10,data+1);
        raw.write(reinterpret_cast<const char*>(data),sizeof(data));
        if(bridge.mask&64)""",
    )
    change(
        "        raw.write(reinterpret_cast<const char*>(data),sizeof(data));\n        check(bool(raw)",
        "        check(bool(raw)",
    )
    return text


def spec():
    return {
        "script": checksum(SCRIPT),
        "program": digest(program()),
        "parent": d.built(),
    }


def built(file=BUILD):
    doc = j.c.load(file, spec())
    if (
        EXE.with_suffix(".cpp").read_text() != program()
        or checksum(EXE) != doc["binary"]
    ):
        raise ValueError("Changed intervention binary")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    src = EXE.with_suffix(".cpp")
    src.write_text(program())
    b.d.source.f.d.h.stage().z.RUNNER.build(src, EXE)
    j.c.save(BUILD, cfg, {"binary": checksum(EXE)}, built)
    print("Verified six intervention sites")


def card_positions(history):
    spans = [
        [index for index, _ in run]
        for is_digit, run in groupby(
            enumerate(history), lambda q: DIGIT <= q[1] < DIGIT + 10
        )
        if is_digit
    ]
    groups = [z for z in spans if len(z) == 3]
    if len(groups) != 4:
        raise ValueError("Expected two other cards, source card and event")
    return groups


def crossed(seq, source, decoy, target, place):
    if seq[source] != target or source <= decoy or place not in (0, 1, 2):
        raise ValueError("Unexpected source")
    low = int(place == 0)
    y = target - DIGIT
    if not low <= y <= 9:
        raise ValueError("Unexpected digit")
    other = DIGIT + low + (y - low + 4) % (10 - low)
    labels = (target, other)
    cases = []
    for wanted in labels:
        for irrelevant in labels:
            row = seq.copy()
            row[source] = wanted
            row[decoy] = irrelevant
            cases.append(row)
    return labels, cases


@cache
def panel():
    depth = t.f.checked()
    small, big = [set(depth[k]["drop"]) for k in ("keep7", "keep4")]
    if (
        not big < small
        or tuple(sorted(small - big)) != LINKS
        or tuple(k - sum(i < k for i in big) for k in LINKS) != SLOTS
    ):
        raise ValueError("Unexpected difference between depth plans")
    result = []
    terms, prompts = tr.commands.manifest()
    paths = tr.inputs()
    by_subject = {}
    later = 2 * tr.probe.N
    for term, seq in zip(terms, prompts, strict=True):
        subject, form, tag, offset, _, target, _ = term
        if offset == 0:
            continue
        idx = later
        later += 1
        if tag not in ("YES", "NO") or offset not in (2, 3, 4):
            continue
        place = offset - 2
        if paths[idx] != seq:
            raise ValueError("Wrong trace position")
        pointers = card_positions(seq[:-offset])
        source = pointers[2][place]
        decoy = pointers[form][place]
        labels, cases = crossed(seq, source, decoy, target, place)
        if by_subject.setdefault((subject, place), labels) != labels:
            raise ValueError("Wrong card digit across forms")
        result.append((subject, place, idx, labels, seq, cases))
    if later != tr.N or len(result) != 216 or len(by_subject) != 72:
        raise ValueError("Unbalanced digit screen")
    return result


def marker(stage):
    if stage not in STAGES:
        raise ValueError("Unknown stage")
    return ROOT / (stage + ".json")


@cache
def inputs(stage):
    marker(stage)
    if stage in (BASE, RESET):
        return [[64 + mask, *seq] for *_, seq, _cases in panel() for mask in (0, 63)]
    return [
        [mask, *seq]
        for subject, *_, cases in panel()
        if (subject < 12) == (stage == TRAIN)
        for seq in cases
        for mask in MODES.values()
    ]


def config(stage):
    _, ref, _, v = f.deployment("keep4", f.TWICE)
    return {
        "native": built(),
        "stage": stage,
        "ref": ref,
        "vector": b.checked_files()["vectors"][v],
        "inputs": digest(inputs(stage)),
        "cases": digest(panel()),
        "traces": [read(tr.marker(k))["digest"] for k in f.CUTS],
    }


def parse(raw, stage):
    def score():
        row = SCORE.unpack(raw.read(SCORE.size))
        top, peak, *scores = row
        if (
            not 0 <= top < 131072
            or not all(math.isfinite(x) for x in row)
            or peak < max(scores)
            or (DIGIT <= top < DIGIT + 10 and peak != scores[top - DIGIT])
        ):
            raise ValueError("Invalid numerical output")
        return row

    rows = []
    if stage in (BASE, RESET):
        # Bitwise comparison at the input to the last down projection. Stopping
        # weights after that point are held at the four-block setting throughout.
        with tr.checked("keep7").open("rb") as a, tr.checked("keep4").open("rb") as b4:
            for _, _, idx, *_ in panel():
                for ref in (a, b4):
                    rows.append(score())
                    ref.seek(idx * tr.STRIDE)
                    n = d.FEATURES * 4
                    if raw.read(n) != ref.read(n):
                        raise ValueError(
                            "Virtual layer selection changed final features"
                        )
                    if ref is b4:
                        extra = tr.EXTRA.unpack(ref.read(tr.EXTRA.size))
                        if rows[-1][:2] != extra[-2:]:
                            raise ValueError("Changed reference logits")
    else:
        rows = [score() for _ in inputs(stage)]
    seconds, rss = b.STATS.unpack(raw.read(b.STATS.size))
    if not 0 < seconds < 7200 or not 0 < rss or raw.read(1):
        raise ValueError("Invalid resource record")
    return rows


def checked(stage, file=None):
    path = marker(stage)
    doc = j.c.load(file or path, config(stage))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Invalid intervention capture")
    with raw.open("rb") as stream:
        rows = parse(stream, stage)
    if stage == RESET and rows != checked(BASE):
        raise ValueError("Intervention failed to roll back")
    return rows


def run(stage):
    path = marker(stage)
    if path.exists():
        return checked(stage)
    cfg = config(stage)
    n, ref, files, v = f.deployment("keep4", f.TWICE)
    verify = t.c.tr.r.t.a.verify
    verify(ref, files)
    tmp, seconds = t.execute(n, files, inputs(stage), EXE, path, b.vector(v))
    verify(ref, files)
    record = {"sha": checksum(tmp), "seconds": seconds}
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, record, lambda file: checked(stage, file))
    print(
        "Verified card interventions",
        stage,
        len(inputs(stage)),
        round(seconds, 2),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield Work(
        "digit-path-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (d.BUILD,),
    )
    deps = [BUILD, *(tr.marker(k) for k in f.CUTS)]
    for stage in STAGES:
        yield Work(
            "digit-path-" + stage,
            marker(stage),
            (*j.c.d.job().command[:-2], SCRIPT.name, stage),
            tuple(deps),
        )
        deps.append(marker(stage))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
