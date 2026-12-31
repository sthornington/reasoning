"""Load and evaluate the constrained readout and its negative controls."""

import subprocess
import sys
from pathlib import Path

import dense_deliberation_trial as t
import dense_verdict_basis as v
from binding_portable import checksum
from width_study import read

d, c, e = v.d, v.c, t.e


def marker(k, arm, panel):
    if arm not in v.ARMS or k not in d.FILES or panel not in t.PANELS:
        raise ValueError("Unsupported test")
    return v.ROOT / k / panel / (arm + ".json")


def layout(k, arm, panel):
    marker(k, arm, panel)
    cfg, paths = t.layout(k, v.f.BASE, panel)
    records = v.checked(k)["files"]
    if arm != v.RESET:
        rec = records[arm]
        paths = (paths[0], v.path(k, arm))
        if any(cfg[key] != rec[key] for key in ("model", "parameters", "bytes")):
            raise ValueError("Deployment changed")
        cfg["adapter"] = rec["adapter"]
    cfg.update(
        sorter=checksum(Path(v.__file__)),
        measure=checksum(Path(__file__)),
        basis=read(v.marker(k))["digest"],
        file=f"basis-{k}-{arm}",
        rule=arm,
        original=read(t.marker(k, v.f.BASE, panel))["digest"],
    )
    if sum(p.stat().st_size for p in paths) != cfg["bytes"]:
        raise ValueError("Different size")
    return cfg, paths


def checked(k, arm, panel, path=None):
    cfg = layout(k, arm, panel)[0]
    data = c.load(path or marker(k, arm, panel), cfg)
    prior = t.checked(k, v.f.BASE, panel)[1] if arm == v.RESET else None
    return cfg, data, t.validate(cfg, data, prior)


def run(k, arm, panel):
    dst = marker(k, arm, panel)
    if dst.is_file():
        return checked(k, arm, panel)
    cfg, files = layout(k, arm, panel)
    dst.parent.mkdir(exist_ok=True, parents=True)
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(e.EXE), *map(str, files)],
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
    c.save(dst, cfg, data, lambda file: checked(k, arm, panel, file))
    print("Verified complete responses", k, arm, panel, flush=True)


def jobs(panel):
    from campaign import Work

    for arm in (v.LONG, v.DROP, v.SHORT, v.SHUFFLE, v.WRONG, v.RESET):
        for k in d.FILES:
            needs = [
                v.marker(k),
                e.BUILD,
                t.marker(k, v.f.BASE, panel),
                t.marker(k, v.f.FREE, panel),
            ]
            if arm == v.RESET:
                needs.extend(marker(k, j, panel) for j in v.WRITES)
            if panel == t.TRANSFER:
                needs.append(marker(k, arm, t.BOUND))
            yield Work(
                f"basis-{panel}-{k}-{arm}",
                marker(k, arm, panel),
                (*d.CMD[:-1], "dense_basis_trial.py", k, arm, panel),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
