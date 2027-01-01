"""Locate premature stopping by separating earlier prompt positions from the last one."""

import math
import os
import struct
import subprocess
from functools import cache
from pathlib import Path

import dense_three_early_mask as mask
import dense_three_stream_cpu as pilot
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit = pilot.fit
ROOT = fit.ROOT / "stopping"
BUILD, EXE = ROOT / "native.json", ROOT / "stop"
READY = ROOT / "restore.json"
BASE, FULL, PAST, LAST, FIRST, LATE, RESET = ORDER = (
    "original",
    "whole",
    "past",
    "last",
    "lower",
    "upper",
    "restore",
)
CUT = "paired106"
RECORD = struct.Struct("<ii4f")
YES, NO, STOP = 57445, 14089, 2


def program():
    text = mask.program(mask.LOGIC)
    for old, new in (
        ("constexpr bool gpu=true;", "constexpr bool gpu=false;"),
        ("    int layer=0;", "    int scope=0;\n    int layer=0;"),
        (
            "std::fill_n(buffer.data()+j+i*256,256,0.0f);",
            """if (scope==1 || (scope==2 && j+channels<n) ||
                     (scope==3 && j+channels==n) ||
                     (scope==4 && layer<=6) || (scope==5 && layer>6))
                    std::fill_n(buffer.data()+j+i*256,256,0.0f);""",
        ),
        ("check(argc==6", "check(argc==7"),
        (
            "bridge.load(argv[5]);",
            """bridge.load(argv[5]);
    bridge.scope=std::stoi(argv[6]);
    check(bridge.scope>=0 && bridge.scope<=5,"Wrong intervention");""",
        ),
    ):
        if text.count(old) != 1:
            raise ValueError("Unexpected stop decoder " + old)
        text = text.replace(old, new)
    start = text.index("        std::vector<llama_token> reply;")
    end = text.index('        check(bool(raw), "Write failed");', start)
    return (
        text[:start]
        + """
        bridge.layer=0; bridge.used=0; bridge.stage=0; bridge.slot=-2;
        bridge.initial=true; bridge.seen=0; bridge.patch=false;
        check(!use && llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0 &&
              bridge.layer==13 && bridge.used==bridge.drop.size() && bridge.stage==2,
              "Missing stop comparison");
        const auto *p=llama_get_logits_ith(ctx,-1);
        check(p,"Missing logits");
        int best=std::max_element(p,p+vocab)-p;
        for(int k=0;k<vocab;k++) check(std::isfinite(p[k]),"Bad logits");
        const int32_t ids[]={best,bridge.choose(p,best)};
        const float values[]={bridge.value,p[2],p[57445],p[14089]};
        raw.write(reinterpret_cast<const char*>(ids),sizeof(ids));
        raw.write(reinterpret_cast<const char*>(values),sizeof(values));
"""
        + text[end:]
    )


@cache
def native():
    z = isolated(mask.prior.base.fresh.logic.native)
    z.ROOT, z.EXE, z.BUILD, z.SCRIPT, z.program = ROOT, EXE, BUILD, SCRIPT, program
    check = z.built
    z.built = lambda file=BUILD: check(file)
    return z


def marker(a):
    if a not in ORDER:
        raise ValueError("Unknown scope")
    return ROOT / (a + ".json")


def config(a):
    return {
        "source": checksum(SCRIPT),
        "reader": checksum(pilot.SCRIPT),
        "native": native().built(),
        "selection": read(mask.READY)["digest"],
        "applied": checksum(mask.head(CUT)),
        "comparison": read(pilot.stage().marker(CUT))["digest"],
        "reference": read(pilot.stage().marker(fit.BASE))["digest"],
        "inputs": digest(pilot.prior.inputs()),
        "scope": a,
    }


def checked(a, file=None):
    p = marker(a)
    doc = fit.local.STORE.load(file or p, config(a))
    raw = p.with_suffix(".bin")
    blob = raw.read_bytes()
    n = len(pilot.prior.inputs())
    repeat = pilot.bridge.d.source.repeats(n)
    if (
        checksum(raw) != doc["sha"]
        or len(blob) != RECORD.size * (n + len(repeat)) + pilot.bridge.STATS.size
    ):
        raise ValueError("Bad measurement")
    rows = list(RECORD.iter_unpack(blob[: -pilot.bridge.STATS.size]))
    if any(
        not 0 <= t < 131072 or not 0 <= k < 131072 or not all(map(math.isfinite, x))
        for t, k, *x in rows
    ) or rows[n:] != [rows[i] for i in repeat]:
        raise ValueError("Unstable comparison")
    if a in (BASE, RESET):
        records, h, *_ = pilot.results(fit.BASE)
        if [(v[1], v[2]) for v in rows[:n]] != [
            (t[0], x) for (t, _), x in zip(records, h, strict=True)
        ]:
            raise ValueError("Intact comparison changed")
    if a == RESET and rows[:n] != checked(BASE):
        raise ValueError("Failed rollback of the diagnostic")
    return rows[:n]


def run_one(a):
    path = marker(a)
    if path.is_file():
        return checked(a)
    cfg = config(a)
    scope = 0 if a == RESET else ORDER.index(a)
    seq = pilot.prior.inputs()
    seq = seq + [seq[i] for i in pilot.bridge.d.source.repeats(len(seq))]
    payload = (
        str(len(seq))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in seq)
    )
    lib = pilot.bridge.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "LD_LIBRARY_PATH": str(lib)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    tmp = path.with_suffix(".partial")
    with path.with_suffix(".log").open("wb") as out:
        subprocess.run(
            [EXE, *fit.parent.parent(), tmp, "4", mask.head(CUT), str(scope)],
            env=env,
            input=payload,
            text=True,
            check=True,
            stderr=out,
        )
    dest = tmp.replace(path.with_suffix(".bin"))
    fit.local.STORE.save(path, cfg, {"sha": checksum(dest)}, lambda p: checked(a, p))
    return checked(a)


def run():
    native().build()
    native().built()
    mask.checked()
    with fit.opened(fit.BASE):
        for a in ORDER:
            rows = run_one(a)
            print(
                "Verified",
                a,
                len(rows),
                "stopped",
                sum(k == STOP for _, k, *_ in rows),
                flush=True,
            )
    mask.checked()


def job():
    from campaign import Work

    return Work(
        "early-stop-localize",
        READY,
        ("flock", ".local/stop-localize.lock", "python3", "-B", SCRIPT.name),
        (mask.READY, pilot.stage().marker(fit.BASE), pilot.stage().marker(CUT)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
