"""Trace and perturb delivery of the four-channel signal on matched reasoning problems."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_identifier as native
import dense_three_logic_profile as profile
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
panel, compact = profile.panel, profile.direct.compact
t, fit = compact.t, compact.fit
ROOT = fit.ROOT / "logic-probe"
BUILD, EXE = ROOT / "native.json", ROOT / "signal"
BASE, DROP, REVERSE, DIFFERENCE, SHARED, SWAP, RESET = ORDER = (
    "natural",
    "removed",
    "negative",
    "difference",
    "shared",
    "swap",
    "restore",
)
EDITS = (DROP, REVERSE)
PATCH = (DIFFERENCE, SHARED, SWAP)
LOG = struct.Struct("<2f")
WORD = struct.Struct("<I")
FLOAT = struct.Struct("<f")
MODEL = fit.BOTH


def program():
    code = compact.x.program(t.MAIN)
    for a, b in (
        (
            "    llama_backend_init();",
            """
    std::ofstream trace(std::string(argv[3])+".trace",std::ios::binary | std::ios::trunc);
    check(bool(trace),"Missing signal trace");
    llama_backend_init();""",
        ),
        (
            "    float value=0;",
            """
    float value=0, original=0, forced=0;
    bool patch=false;""",
        ),
        (
            'check(bool(std::cin >> n) && n > 4 && n + budget < 512, "Wrong context");',
            """
        int use;
        uint32_t bits;
        check(bool(std::cin >> n >> use >> bits) && (use==0 || use==1),"Bad intervention");
        n-=2;
        check(n>4 && n+budget<512,"Wrong context");
        std::memcpy(&bridge.forced,&bits,sizeof(bits));
        check(std::isfinite(bridge.forced) && (use || bits==0),"Wrong signal");""",
        ),
        (
            "bridge.stage=0; bridge.slot=-2;",
            "bridge.stage=0; bridge.slot=-2; bridge.patch=use && step==0;",
        ),
        (
            'check(std::isfinite(b.value),"Bad activation");',
            """
        check(std::isfinite(b.value),"Bad activation");
        b.original=b.value;
        if(b.patch) b.value=b.forced;""",
        ),
        (
            "            best=bridge.choose(p,best);",
            """
            if(step==0) {
                float pair[]={bridge.original,bridge.value};
                trace.write(reinterpret_cast<const char*>(pair),sizeof(pair));
            }
            best=bridge.choose(p,best);""",
        ),
        (
            "    raw.close();",
            '    trace.close(); check(bool(trace),"Failed signal trace"); raw.close();',
        ),
    ):
        if code.count(a) != 1:
            raise ValueError("Changed delivery path: " + a)
        code = code.replace(a, b)
    return code


@cache
def instrument():
    z = isolated(native)
    z.ROOT, z.BUILD, z.EXE, z.SCRIPT = ROOT, BUILD, EXE, SCRIPT
    z.program = program
    built = z.built
    z.built = lambda file=BUILD: built(file)
    return z


def marker(arm):
    if arm not in ORDER:
        raise ValueError("Unregistered treatment")
    return ROOT / (arm + ".json")


def path(arm):
    marker(arm)
    return ROOT / (arm + ".head") if arm in EDITS else fit.path(MODEL)


def edit(src, arm):
    """Zero or reverse the stored output vector. Leave command scores intact."""
    if arm not in EDITS or len(src) <= t.b.VECTOR.size:
        raise ValueError("Expected a complete deployment head")
    values = t.b.VECTOR.unpack_from(src)
    if not all(map(math.isfinite, values[4:])) or not any(values[4:]):
        raise ValueError("Empty or invalid delivery")
    weights = [0.0 if arm == DROP else -v for v in values[4:]]
    return t.b.VECTOR.pack(*values[:4], *weights) + src[t.b.VECTOR.size :]


@cache
def inputs():
    seq = compact.inputs(compact.TRANSFER)
    qs = panel.stage().questions()
    if seq != panel.stage().ids() or len(seq) != len(qs) or len(qs) != panel.N:
        raise ValueError("Unmatched sealed transfer inputs")
    profile.indices(qs)
    return seq


def paired(qs, signals, arm):
    if (
        arm not in PATCH
        or len(qs) != len(signals)
        or not all(map(math.isfinite, signals))
    ):
        raise ValueError("Unexpected comparison")
    out = [None] * len(qs)
    for a, b, c, d in profile.indices(qs).values():
        for i, j in ((a, c), (b, d), (c, a), (d, b)):
            own, other = signals[i], signals[j]
            value = {
                DIFFERENCE: (own - other) / 2,
                SHARED: (own + other) / 2,
                SWAP: other,
            }[arm]
            out[i] = FLOAT.unpack(FLOAT.pack(value))[0]
    return out


@cache
def requests(arm):
    seq = inputs()
    if arm not in PATCH:
        return [[0, 0, *x] for x in seq]
    values = paired(panel.stage().questions(), checked(BASE)[1], arm)
    return [
        [1, WORD.unpack(FLOAT.pack(v))[0], *x] for x, v in zip(seq, values, strict=True)
    ]


def config(arm):
    marker(arm)
    original = compact.config(MODEL, compact.TRANSFER)
    if original["head"] != checksum(fit.path(MODEL)):
        raise ValueError("Changed reference head")
    return {
        "driver": checksum(SCRIPT),
        "pairing": checksum(Path(profile.__file__)),
        "native": instrument().built(),
        "arm": arm,
        "deployment": original,
        "earlier": read(compact.marker(fit.RESET, compact.TRANSFER))["digest"],
        "inputs": digest(requests(arm)),
    }


def verify_trace(rows, repeats, req):
    n = len(req)
    if len(rows) != n + len(repeats) or rows[n:] != [rows[i] for i in repeats]:
        raise ValueError("Non-replicating signals")
    for (own, value), control in zip(rows[:n], req, strict=True):
        use, bits = control[:2]
        desired = FLOAT.unpack(WORD.pack(bits))[0] if use else own
        if not math.isfinite(own) or not math.isfinite(value) or value != desired:
            raise ValueError("Wrong applied signal")
    return [a for a, b in rows[:n]]


@cache
def checked(arm, file=None):
    p = marker(arm)
    doc = t.j.c.load(file or p, config(arm))
    raw, log = p.with_suffix(".bin"), p.with_suffix(".trace")
    if (
        doc["files"] != [checksum(k) for k in (raw, log, path(arm))]
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Changed logic trial")
    if arm in EDITS and path(arm).read_bytes() != edit(
        fit.path(MODEL).read_bytes(), arm
    ):
        raise ValueError("Changed other head weights")
    rows, seconds, rss = t.b.parse(raw.read_bytes(), panel.N)
    signals = verify_trace(
        list(LOG.iter_unpack(log.read_bytes())),
        t.b.d.source.repeats(panel.N),
        requests(arm),
    )
    if arm == BASE:
        original = compact.checked(MODEL, panel=compact.TRANSFER)[0]
        if original != rows:
            raise ValueError("Instrumentation altered a compact reply")
    else:
        before, natural, *_ = checked(BASE)
        if natural != signals or (arm == RESET and before != rows):
            raise ValueError("Unexpected signal change or failed restoration")
        if arm in PATCH and any(
            a != b and a[0][0] == b[0][0] for a, b in zip(before, rows, strict=True)
        ):
            raise ValueError("First-token patch changed a later token in isolation")
    return rows, signals, seconds, rss


def run(arm):
    p = marker(arm)
    if p.exists():
        return checked(arm)
    cfg = config(arm)
    seq = requests(arm)
    if arm in EDITS:
        path(arm).write_bytes(edit(fit.path(MODEL).read_bytes(), arm))
    head = checksum(path(arm))
    n, ref, files, _ = compact.deployment()
    verify = t.t.c.tr.r.t.a.verify
    verify(ref, files)
    tmp, sec = t.t.execute(
        n,
        files,
        seq + [seq[i] for i in t.b.d.source.repeats(panel.N)],
        EXE,
        p,
        path(arm),
    )
    verify(ref, files)
    tmp.replace(p.with_suffix(".bin"))
    Path(str(tmp) + ".trace").replace(p.with_suffix(".trace"))
    doc = {
        "files": [checksum(p.with_suffix(s)) for s in (".bin", ".trace")] + [head],
        "seconds": sec,
    }
    t.j.c.save(p, cfg, doc, lambda f: checked(arm, f))
    print(
        "Verified initial signals and autonomous replies",
        arm,
        len(seq),
        round(sec, 2),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield Work(
        "logic-delivery-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (compact.x.BUILD,),
    )
    deps = [BUILD, compact.marker(fit.RESET, compact.TRANSFER), panel.SEAL]
    for arm in ORDER:
        yield Work(
            "logic-delivery-" + arm,
            marker(arm),
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(marker(arm))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            instrument().build()
        else:
            run(sys.argv[1])
