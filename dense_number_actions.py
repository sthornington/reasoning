"""Test independent tool paths on the three numerical selection rules."""

import subprocess
import sys
from pathlib import Path

import dense_card_engine as e
import dense_number_pack as pack
from binding_portable import checksum
from width_study import read

n, u, c = pack.n, pack.u, pack.c
ROOT = pack.ROOT / "actions"


def marker(arm, year=False):
    if arm not in n.METHODS:
        raise ValueError("Unknown selection")
    return ROOT / (("year-" if year else "") + arm + ".json")


def layout(arm, year=False):
    rec, files = pack.verify(arm)
    cfg = e.config(u.D, year)
    if cfg["switch"] != "0\n":
        raise ValueError("Expected static reference")
    cfg.update(
        study=checksum(Path(__file__)),
        physical=read(pack.TEST)["digest"],
        exports=read(pack.FILES)["digest"],
        file=arm,
        owner=rec["owner"],
        **{k: rec[k] for k in ("model", "adapter", "parameters", "bytes")},
    )
    return cfg, files


def validate(cfg, data, year):
    result = e.validate(cfg, data)[e.STATIC]
    owner = cfg["owner"]
    if owner != cfg["file"]:
        if owner in u.ARMS:
            prior = e.checked(owner, year=year)[2][e.STATIC]
        else:
            prior = checked(owner, year=year)[2]
        if e.v.replay(prior[1], "direct") != e.v.replay(result[1], "direct"):
            raise ValueError("Identical physical files diverged")
    return result


def checked(arm, path=None, year=False):
    cfg = layout(arm, year)[0]
    data = c.load(path or marker(arm, year), cfg)
    return cfg, data, validate(cfg, data, year)


def run(arm, year=False):
    dst = marker(arm, year)
    if dst.exists():
        return checked(arm, year=year)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, files = layout(arm, year)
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
            runner = e.Engine(proc, cfg["switch"])
            trials = {
                order: e.collect(runner, e.STATIC, order, year) for order in e.ORDERS
            }
            runner.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Native shutdown failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text or pack.verify(arm)[1] != files:
        raise ValueError("Wrong deployment")
    buffers = e.t.p.budgets(text, e.t.b.DUAL, adapter=True)
    for value in trials.values():
        value["data"]["buffers"] = buffers
    data = {"buffers": buffers, "working": runner.memory, "runs": {e.STATIC: trials}}
    c.save(dst, cfg, data, lambda path: checked(arm, path, year))
    print(
        "Verified",
        arm,
        {k: len(v) for k, v in e.validate(cfg, data)[e.STATIC][0].items()},
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*n.m.rank.g.c.d.job().command[:-2], "dense_number_actions.py")
    for year in (False, True):
        needs = (
            pack.TEST,
            e.BUILD,
            e.marker(u.D, year),
            *(e.marker(k, year) for k in u.ARMS),
        )
        for j, arm in enumerate(n.METHODS):
            # A repeated placement has to replay its first owner in full.
            prior = (marker(arm, False),) if year else ()
            prior += tuple(marker(k, year) for k in n.METHODS[:j])
            name = "year" if year else "catalog"
            yield Work(
                f"numbers-{name}-{arm}",
                marker(arm, year),
                (*cmd, arm, name),
                (*needs, *prior),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1], {"year": True, "catalog": False}[sys.argv[2]])
