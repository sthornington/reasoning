"""Locate a causal correction for the first work position across physical widths."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_scale_bridge_capture as x
import dense_scale_stop as stop
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, s, c, j = stop.t, x.s, x.c, x.j
ROOT = t.ROOT / "entry"
SCRIPT = Path(__file__)
BUILD = ROOT / "native.json"
EXE = ROOT / "entry"
SITES = (0, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 20, 22)
PARENT, FIT, BACK = x.PARENT, x.FIT, x.BACK
SCAN, HELD = "scan", "held"
ORDER = (PARENT, FIT, SCAN, HELD, BACK)
N, DEV, TEST = 144, 24, 64
SIZE = 3 * N + DEV + 3 * TEST
DUP = (0, N, 2 * N, 3 * N, 3 * N + DEV, SIZE - 1)
FIELDS = ("work", "direct", "end")
LABELS = ("base", "self", "mean", "reverse", "direct", "restore")
REC = struct.Struct("<ff")


def split(qs, ids, first):
    groups = sorted({(q.kind, q.group) for q in qs})
    if len(qs) != 12 * len(groups) or len(set(map(tuple, ids))) != len(qs):
        raise ValueError("Incomplete groups")
    fit = []
    pairs = []
    for kind in sorted({g[0] for g in groups}):
        same = [k for h, k in groups if h == kind]
        if len(same) != 8:
            raise ValueError("Different group count")
        for i, name in enumerate(same):
            group = [(q, v) for q, v in zip(qs, ids, strict=True) if q.group == name]
            if first and i < 4:
                fit.extend(group)
                continue
            pick = [
                (q, v)
                for q, v in group
                if q.code == tuple(s.CODES)[i % 3] and q.direction == i % 2
            ]
            if (
                len(pick) != 2
                or {q.side for q, _ in pick} != {0, 1}
                or pick[0][0].answer == pick[1][0].answer
            ):
                raise ValueError("Broken premise pair")
            pairs.extend(sorted(pick, key=lambda a: a[0].side))
    return fit, pairs


def triple(data):
    if any(v[-4:] != [34, 35, 6566, 1058] for _, v in data):
        raise ValueError("Different answer template")
    return (
        [v[:-3] for _, v in data]
        + [v for _, v in data]
        + [v + [stop.TOKENS[q.answer]] for q, v in data]
    )


@cache
def inputs():
    train, dev = split(s.study()[s.TRAIN], x.r.origin.inputs()[s.TRAIN], True)
    extra, held = split(t.panel().study()[s.TEST], t.student().inputs()[s.TEST], False)
    if extra or (len(train), len(dev), len(held)) != (N, DEV, TEST):
        raise ValueError("Changed split")
    seq = triple(train) + triple(dev)[:DEV] + triple(held)
    if len(seq) != SIZE or len(set(map(tuple, seq))) != SIZE:
        raise ValueError("Overlapping prompts")
    return seq, [stop.TOKENS[q.answer] for q, v in held]


def prompts(m):
    seq = inputs()[0]
    if m == SCAN:
        return seq[3 * N : 3 * N + DEV]
    if m == HELD:
        return seq[-3 * TEST :]
    return seq + [seq[i] for i in DUP]


def marker(m):
    if m not in ORDER:
        raise ValueError("Unknown probe")
    return ROOT / (m + ".json")


def features(m=FIT):
    return marker(m).with_suffix(".hidden")


def source():
    text = c.trace.source()
    old = next(v for v in text.splitlines() if "const float stats[]" in v)
    for a, b in [
        ("constexpr int dim = 3072,", f"constexpr int dim = {x.f.W},"),
        (
            "struct Capture {",
            SCRIPT.with_suffix(".inc").read_text() + "\nstruct Capture { Entry entry;",
        ),
        (
            '    if (ask) return match || !std::strcmp(t->name, "result_norm");',
            """    bool ff=tap.entry.want(t,s);
    if (ask) return match || ff || !std::strcmp(t->name, "result_norm");
    if (ff) {tap.entry.gather(t,s); return true;}""",
        ),
        (
            "        tap.site++;",
            "        tap.entry.apply(t,s,tap.last[s].data()); tap.site++;",
        ),
        ("argc == 5", "argc == 10"),
        ("    Capture state;", "    Capture state; state.entry.init(argv);"),
        (
            "        for (int i = 0; i < n; ++i) {",
            "        bool work=false; for (int i = 0; i < n; ++i) {",
        ),
        (
            "            int k = llama_batch_ext_add_token(batch, 0, token);",
            "            work=token==34; int k = llama_batch_ext_add_token(batch, 0, token);",
        ),
        (
            "        state.count = 0;",
            """        auto &entry=state.entry;
        entry.n=n; entry.index=j; entry.fields=0;
        for(int arm=0;arm<entry.passes();++arm) {
        entry.arm=arm; entry.touched=false;
        state.count = 0;""",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.last.data()), sizeof(state.last));",
            "",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.values.data()), dim * sizeof(float));",
            "",
        ),
        (
            old,
            """        int top=0,rival=0;
        for(int k=1;k<vocab;++k) {
            if(p[k]>p[top]) top=k;
            if(k!=2 && k!=35 && p[k]>p[rival]) rival=k;
        }
        int label=(top==2 || top==35 || (!work && (top==yes || top==no || top==1349 || top==1398))) ? top : 0;
        const float stats[] = {float(label),p[2]-p[rival]};
        entry.finish_prompt();""",
        ),
        ("        if (j == 0 ||", "        }\n        if (j == 0 ||"),
        ("    raw.close();", "    state.entry.finish(raw);\n    raw.close();"),
    ]:
        if text.count(a) != 1:
            raise ValueError("Unexpected native hook")
        text = text.replace(a, b)
    return text


def build_config():
    return {
        "driver": checksum(SCRIPT),
        "source": digest(source()),
        "parent": c.trace.built(),
    }


def built(file=BUILD):
    v = j.c.load(file, build_config())
    if v["sha"] != checksum(EXE) or EXE.with_suffix(".cpp").read_text() != source():
        raise ValueError("Changed entry executable")
    return v


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    path = EXE.with_suffix(".cpp")
    path.write_text(source())
    x.z.RUNNER.build(path, EXE)
    j.c.save(BUILD, build_config(), {"sha": checksum(EXE)}, built)


def site(rows):
    if len(rows) != DEV or any(len(r) != len(SITES) + 3 for r in rows):
        raise ValueError("Wrong selection sample")
    return max(
        range(len(SITES)), key=lambda k: sum(r[0][1] - r[k + 2][1] for r in rows)
    )


def config(m):
    marker(m)
    return {
        "source": built(),
        "driver": checksum(SCRIPT),
        "sites": list(SITES),
        "fit": x.deployment(FIT)[1],
        "donor": x.deployment(PARENT)[1],
        "order": digest(inputs()),
        "mode": m,
        "prior": [read(marker(v))["digest"] for v in ORDER[: ORDER.index(m)]],
    }


def parse(m, raw, base=None):
    n = len(prompts(m))
    prior = m in (SCAN, HELD)
    passes = len(SITES) + 3 if m == SCAN else len(LABELS) if m == HELD else 1
    size = 0 if prior else 2 * len(SITES) * x.f.W * 8
    if len(raw) != n * passes * REC.size + size:
        raise ValueError("Bad entry size")
    if size and not all(
        math.isfinite(v) for (v,) in struct.iter_unpack("<d", raw[-size:])
    ):
        raise ValueError("Nonfinite residual")
    out = []
    for i, ids in enumerate(prompts(m)):
        rows = []
        for k in range(passes):
            token, gap = REC.unpack_from(raw, (i * passes + k) * REC.size)
            allowed = (0, 2, 35) if ids[-1] == 34 else (0, 2, 35, *stop.TOKENS.values())
            if (
                token not in allowed
                or not math.isfinite(gap)
                or token == 2
                and gap < 0
                or token not in (2, 35)
                and gap > 0
            ):
                raise ValueError("Inconsistent stopping margin")
            rows.append([int(token), gap])
        if prior:
            which = i + (3 * N if m == SCAN else 3 * N + DEV)
            if not rows[0] == rows[1] == rows[-1] == base[which][0]:
                raise ValueError("Changed opening on self, replay or rollback")
        out.append(rows)
    if not prior:
        if out[SIZE:] != [out[i] for i in DUP]:
            raise ValueError("Unstable repeated prompt")
        out = out[:SIZE]
    return out


def checked(m, file=None, verify=False):
    data = j.c.load(file or marker(m), config(m))
    raw = marker(m).with_suffix(".bin")
    if (
        len(data["rows"]) != (DEV if m == SCAN else TEST * 3 if m == HELD else SIZE)
        or not 0 < data["seconds"] < 1800
    ):
        raise ValueError("Missing entry rows")
    if (
        m == SCAN
        and data["chosen"] != site(data["rows"])
        or m == HELD
        and data["chosen"] != checked(SCAN)["chosen"]
    ):
        raise ValueError("Changed site choice")
    if m in (FIT, BACK):
        if features(m).stat().st_size != 6 * N * len(SITES) * x.width(FIT) * 4:
            raise ValueError("Bad feature length")
        if verify and checksum(features(m)) != data["features"]:
            raise ValueError("Changed feature file")
    if m == BACK:
        old = checked(FIT)
        if any(old[k] != data[k] for k in ("features", "sha", "rows")):
            raise ValueError("Failed reload")
    if verify:
        base = checked(FIT)["rows"] if m in (SCAN, HELD) else None
        if (
            data["sha"] != checksum(raw)
            or parse(m, raw.read_bytes(), base) != data["rows"]
        ):
            raise ValueError("Corrupt trace")
    return data


def run(m):
    dest = marker(m)
    if dest.exists():
        return checked(m, verify=True)
    cfg = config(m)
    base = None
    if m in (SCAN, HELD):
        checked(PARENT, verify=True)
        base = checked(FIT, verify=True)["rows"]
    choice = checked(SCAN, verify=True)["chosen"] if m == HELD else -1
    w, ref, paths = x.deployment(m if m == PARENT else FIT)
    x.r.t.a.verify(ref, paths)
    cols = dest.with_suffix(".columns")
    tmp, seconds = c.base.native.execute(
        w,
        paths,
        prompts(m),
        EXE,
        dest,
        extra=(
            m,
            str(choice),
            cols,
            marker(PARENT).with_suffix(".bin"),
            marker(FIT).with_suffix(".bin"),
        ),
    )
    x.r.t.a.verify(ref, paths)
    rows = parse(m, tmp.read_bytes(), base)
    data = {
        "sha": checksum(tmp),
        "seconds": seconds,
        "rows": rows,
        "chosen": site(rows) if m == SCAN else choice,
    }
    if m in (FIT, BACK):
        data["features"] = checksum(cols)
        cols.replace(features(m))
    tmp.replace(dest.with_suffix(".bin"))
    j.c.save(dest, cfg, data, lambda q: checked(m, q, True))
    print("Verified work-state injection", m, len(rows), round(seconds, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "entry-probe",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (c.trace.BUILD,),
    )
    deps = [
        BUILD,
        x.d.READY,
        t.student().marker(c.RESET, t.LONG),
        x.r.origin.marker(x.r.t.WIDE),
    ]
    for m in ORDER:
        yield Work(
            "entry-state-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            build()
        else:
            run(sys.argv[1])
