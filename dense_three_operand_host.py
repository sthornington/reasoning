"""Memory-limited CPU captures for the numerical intervention study."""

import os
import subprocess
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_operand_pairs as panel
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
n, c = panel.n, panel.c
SITES = (10, 13, 14)
ROOT = panel.ROOT / "cpu"
MODEL = n.MODELS[1]
STORAGE = n.D * len(SITES) * 4


def program(kind):
    text = n.program(kind)
    for a, b in (
        ("constexpr bool gpu=true;", "constexpr bool gpu=false;"),
        (
            "for(auto &state:probe.values) {",
            """for(int site:{10,13,14}) {
                const auto &state=probe.values[site];""",
        ),
        (
            'check(bool(raw),"Action write failed");',
            """check(bool(raw),"Action write failed");
        if(j%24==0) std::cout<<"Observed "<<j+1<<" of "<<rows<<std::endl;""",
        ),
    ):
        if text.count(a) != 1:
            raise ValueError("Unexpected native code")
        text = text.replace(a, b)
    return text


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)


def marker(s):
    if s not in panel.ALL:
        raise ValueError("Unknown capture")
    return ROOT / (s + ".json")


def spec(s):
    return {
        "script": checksum(SCRIPT),
        "base": checksum(n.SCRIPT),
        "program": native.built(),
        "model": n.z.export.engine().deployment(MODEL)[1],
        "restore": read(c.study().marker(MODEL, c.RESET))["digest"],
        "task": checksum(panel.SCRIPT),
        "prompts": panel.validate(),
        "arm": s,
        "sites": list(SITES),
    }


@cache
def checked(s, file=None):
    dest = marker(s)
    if n.STORE.load(file or dest, spec(s)) != n.hashes(dest):
        raise ValueError("Changed CPU activation capture")
    ids, sec, rss = n.check_rows(dest, STORAGE, len(panel.requests(s)))
    if s in panel.p.TEST and ids[:288] != c.study().checked(MODEL, c.RESET)[s][3][:288]:
        raise ValueError("CPU and GPU tokenizations disagree")
    return dest.with_suffix(".bin"), sec, rss


def capture(s, files):
    path = marker(s)
    cfg = spec(s)
    v = [n.prior.encode(z) for z in panel.requests(s)]
    v.extend([v[i] for i in n.z.trial.stage.b.d.source.repeats(len(v))])
    inp = (
        str(len(v))
        + "\n"
        + "".join(" ".join(map(str, [len(row), *row])) + "\n" for row in v)
    )
    tmp = path.with_suffix(".partial")
    log = path.with_suffix(".log")
    lib = n.z.trial.stage.b.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(lib) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    with log.open("wb") as out:
        subprocess.run(
            [native.EXE, *files, tmp, "3", "capture"],
            env=env,
            input=inp,
            text=True,
            stderr=out,
            check=True,
        )
    if "offloaded 16/16" in log.read_text(errors="replace"):
        raise ValueError("Unexpected GPU activity")
    Path(str(tmp) + ".ids").replace(path.with_suffix(".ids"))
    tmp.replace(path.with_suffix(".bin"))
    n.STORE.save(path, cfg, n.hashes(path), lambda f: checked(s, f))
    _, sec, rss = checked(s)
    print("Verified CPU activations", s, round(sec, 2), round(rss, 2), flush=True)


def run():
    native.built()
    with n.z.export.engine().active(MODEL) as files:
        for s in panel.ALL:
            if marker(s).is_file():
                checked(s)
            else:
                capture(s, files)


def jobs():
    b = next(n.jobs())
    yield replace(
        b,
        key="operand-host-build",
        marker=native.BUILD,
        command=(*b.command[:-2], SCRIPT.name, "build"),
        requires=(n.native.BUILD,),
    )
    from campaign import Work

    yield Work(
        "operand-host-trace",
        marker(panel.OTHER),
        ("flock", ".local/operand-host.lock", "python3", "-Bu", SCRIPT.name, "run"),
        (native.BUILD, c.study().marker(MODEL, c.RESET)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            native.build()
            native.built()
        elif sys.argv[1:] == ["run"]:
            run()
        else:
            raise ValueError("Unknown CPU job")
