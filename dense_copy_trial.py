"""Test the physical recovery of duplicate writes with the unchanged sampler."""

import subprocess
import sys
from pathlib import Path

import dense_budget_trial as prior
import dense_copy_adapter as copies
from binding_portable import checksum
from width_study import read

t, e, c = prior.t, prior.e, prior.c


def marker(k, arm, panel):
    if (
        arm not in (*copies.WRITES, copies.RESET)
        or k not in copies.LAYOUTS
        or panel not in t.PANELS
    ):
        raise ValueError("Wrong conditioned trial")
    return copies.ROOT / k / panel / (arm + ".json")


def layout(k, arm, panel):
    marker(k, arm, panel)
    cfg, files = prior.layout(k, panel)
    records = copies.checked()["exports"][k]
    if arm != copies.RESET:
        rec = records[arm]
        if any(cfg[key] != rec[key] for key in ("model", "bytes", "parameters")):
            raise ValueError("Changed architecture")
        files = (files[0], copies.path(k, arm))
        cfg["adapter"] = rec["adapter"]
    cfg.update(
        export=read(copies.DONE)["digest"],
        measurement=checksum(Path(__file__)),
        baseline=read(prior.marker(k, panel))["digest"],
        rule=arm,
        file=f"copies-{k}-{arm}",
    )
    if sum(file.stat().st_size for file in files) != cfg["bytes"]:
        raise ValueError("Changed deployment bytes")
    return cfg, files


def checked(k, arm, panel, path=None):
    cfg = layout(k, arm, panel)[0]
    data = c.load(path or marker(k, arm, panel), cfg)
    ref = prior.checked(k, panel)[1] if arm == copies.RESET else None
    return cfg, data, t.validate(cfg, data, ref)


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

    for arm in (*copies.WRITES, copies.RESET):
        for k in copies.LAYOUTS:
            needs = [copies.DONE, prior.marker(k, panel), e.BUILD]
            if arm == copies.RESET:
                needs.extend(marker(k, q, panel) for q in copies.WRITES)
            if panel == t.TRANSFER:
                needs.append(marker(k, arm, t.BOUND))
            yield Work(
                f"copy-{panel}-{k}-{arm}",
                marker(k, arm, panel),
                (*t.d.CMD[:-1], "dense_copy_trial.py", k, arm, panel),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
