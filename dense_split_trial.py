"""Check independent actions with common and differential verdict corrections."""

import subprocess
import sys
from pathlib import Path

import dense_action_split as f
import dense_budget_trial as prior
from binding_portable import checksum
from width_study import read

t, e, c = prior.t, prior.e, prior.c


def marker(k, arm, panel):
    if arm not in f.ARMS or k not in f.ac.FILES or panel not in t.PANELS:
        raise ValueError("Wrong conditioned trial")
    return f.marker(k).parent / panel / (arm + ".json")


def layout(k, arm, panel):
    marker(k, arm, panel)
    cfg, files = prior.layout(k, panel)
    records = f.checked(k)["edits"]
    if arm != f.RESET:
        rec = records[arm]
        if cfg["model"] != rec["model"]:
            raise ValueError("Changed architecture")
        files = (files[0], f.path(k, arm))
        cfg.update({j: rec[j] for j in ("bytes", "parameters", "adapter")})
    cfg.update(
        export=read(f.marker(k))["digest"],
        measurement=checksum(Path(__file__)),
        baseline=read(prior.marker(k, panel))["digest"],
        rule=arm,
        file=f"split-actions-{k}-{arm}",
    )
    if sum(file.stat().st_size for file in files) != cfg["bytes"]:
        raise ValueError("Changed deployment bytes")
    return cfg, files


def checked(k, arm, panel, path=None):
    cfg = layout(k, arm, panel)[0]
    data = c.load(path or marker(k, arm, panel), cfg)
    ref = prior.checked(k, panel)[1] if arm == f.RESET else None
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

    for arm in f.ARMS:
        for k in f.ac.FILES:
            needs = [f.marker(k), prior.marker(k, panel), e.BUILD]
            if arm == f.RESET:
                needs.extend(marker(k, q, panel) for q in f.RULES)
            if panel == t.TRANSFER:
                needs.append(marker(k, arm, t.BOUND))
            yield Work(
                f"split-actions-{panel}-{k}-{arm}",
                marker(k, arm, panel),
                (*t.d.CMD[:-1], "dense_split_trial.py", k, arm, panel),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
