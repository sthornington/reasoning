"""Apply the start-position contribution ranking to previously untested layers."""

import subprocess
import sys
from pathlib import Path

import dense_copy_adapter as copies
import dense_gate_decision as gate
import dense_start_scan as scan
from binding_portable import checksum
from skills_probe import digest
from width_study import read

prior, t, e, c = gate.prior, gate.t, gate.e, gate.c
ROOT = gate.ROOT / "repeat"
EXE, CPP, BUILD = ROOT / "run", ROOT / "run.cpp", ROOT / "build.json"
TARGETS = {10: (3, 8356), 17: (0, 8352)}
BASE, RESET = gate.BASE, gate.RESET


def rows(i):
    top, twin = TARGETS[i]
    return {
        BASE: (),
        "leader": (top,),
        "twin": (twin,),
        "near": (2,),
        "spare": tuple(k for k in range(256) if k != top),
        "spare2": tuple(k for k in range(256) if k != 2),
        "whole": tuple(range(256)),
        RESET: (),
    }


def verify(stats, origin):
    result = {}
    for i, v in enumerate(stats):
        if i == 2 or v["check"] <= 0.5:
            continue
        top = v["index"]
        if v["winner"] != top or origin[i].count(top) != 1:
            raise ValueError("Changed winner or match")
        result[i] = (top, copies.N + origin[i].index(top))
    if result != TARGETS:
        raise ValueError("Different replication sites")


def source():
    text = gate.source()
    for old, new in [
        ("argc>=3 && argc<=259", "argc>=4 && argc<=260"),
        ("for(int i=3; i<argc; ++i)", "for(int i=4; i<argc; ++i)"),
        (
            '    auto *gate=const_cast<ggml_tensor*>(model->get_tensor("blk.2.ffn_gate.weight"));',
            """    int layer=std::stoi(argv[3]);
    require(layer==10 || layer==17,"Unregistered intervention");
    auto key="blk."+std::to_string(layer)+".ffn_gate.weight";
    auto *gate=const_cast<ggml_tensor*>(model->get_tensor(key.c_str()));""",
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError("Unexpected parent")
        text = text.replace(old, new)
    return text


def spec():
    return {
        "native": e.built(),
        "cpp": digest(source()),
        "runtime": e.runtime(),
        "script": checksum(Path(__file__)),
    }


def built(file=None):
    out = c.load(file or BUILD, spec())
    if CPP.read_text() != source() or out != {"exe": checksum(EXE)}:
        raise ValueError("Changed gate experiment")
    return out


def build():
    if BUILD.is_file():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    CPP.write_text(source())
    e.m.p.p.BUILD.build(CPP, EXE)
    if subprocess.check_output([EXE], env=e.m.p.env()) != b"Ready\n":
        raise ValueError("Unlinked gate experiment")
    c.save(BUILD, spec(), {"exe": checksum(EXE)}, built)


def marker(i, arm, panel):
    if i not in TARGETS or arm not in rows(i) or panel not in t.PANELS:
        raise ValueError("Invalid intervention")
    return ROOT / str(i) / panel / (arm + ".json")


def layout(i, arm, panel):
    marker(i, arm, panel)
    verify(scan.checked(), copies.checked()["origins"])
    cfg, files = prior.layout(gate.WIDE, panel)
    cfg.update(
        experiment=spec(),
        build=built(),
        rule=arm,
        original=read(prior.marker(gate.WIDE, panel))["digest"],
        ranking=read(scan.DONE)["digest"],
        matched=read(copies.DONE)["digest"],
        layer=i,
        source_gate=checksum(Path(gate.__file__)),
        removed=list(rows(i)[arm]),
    )
    return cfg, files


def checked(i, arm, panel, file=None):
    cfg, _ = layout(i, arm, panel)
    doc = c.load(file or marker(i, arm, panel), cfg)
    ref = prior.checked(gate.WIDE, panel)[1] if arm in (BASE, RESET) else None
    return cfg, doc, t.validate(cfg, doc, ref)


def run(i, arm, panel):
    dst = marker(i, arm, panel)
    if dst.is_file():
        return checked(i, arm, panel)
    cfg, files = layout(i, arm, panel)
    dst.parent.mkdir(exist_ok=True, parents=True)
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [EXE, *files, str(i), *map(str, rows(i)[arm])],
            env=e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            engine = e.Engine(proc, cfg["switch"])
            data = t.collect(engine, panel)
            engine.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Native shutdown failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong deployment")
    buffers = e.t.p.budgets(text, e.t.b.DUAL, adapter=True)
    data["buffers"] = buffers
    if panel == t.TRANSFER:
        data["catalog"]["buffers"] = buffers
        for run in data["catalog"]["runs"][e.STATIC].values():
            run["data"]["buffers"] = buffers
    c.save(dst, cfg, data, lambda file: checked(i, arm, panel, file))
    print("Verified complete responses", arm, panel, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "repeat-build",
        BUILD,
        ("python3", "dense_start_repeat.py", "build"),
        (e.BUILD, gate.BUILD),
    )
    for panel in t.PANELS:
        for arm in rows(10):
            for i in TARGETS:
                needs = [
                    BUILD,
                    prior.marker(gate.WIDE, panel),
                    gate.marker(gate.RESET, panel),
                    scan.DONE,
                    copies.DONE,
                ]
                if arm != BASE:
                    needs.append(marker(i, BASE, panel))
                if arm == RESET:
                    needs.extend(
                        marker(i, k, panel) for k in rows(i) if k not in (BASE, RESET)
                    )
                if panel == t.TRANSFER:
                    needs.append(marker(i, arm, t.BOUND))
                yield Work(
                    f"repeat-{panel}-{i}-{arm}",
                    marker(i, arm, panel),
                    (*t.d.CMD[:-1], "dense_start_repeat.py", str(i), arm, panel),
                    tuple(needs),
                )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(int(sys.argv[1]), *sys.argv[2:])
