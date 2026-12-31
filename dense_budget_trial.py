"""Check the adaptive layouts on complete comparisons and autonomous actions."""

import subprocess
import sys
from pathlib import Path

import dense_budget_pack as pack
import dense_deliberation_trial as t
from binding_portable import checksum
from width_study import read

e, c = t.e, t.c
ORDER = (pack.WIDE, *pack.KEYS[:3], pack.SLICED, *pack.KEYS[3:], pack.RESTORE)


def marker(k, panel):
    if k not in ORDER or panel not in t.PANELS:
        raise ValueError("Unknown budget trial")
    return pack.ROOT / panel / (k + ".json")


def layout(k, panel):
    marker(k, panel)
    info, files = pack.verify(k)
    cfg = e.config(t.u.D)
    cfg.update(
        trial=checksum(Path(__file__)),
        exports=read(pack.DONE)["digest"],
        file=f"width-{k}",
        rule=k,
        test=panel,
        source=[
            checksum(Path(m.__file__))
            for m in (t, t.b, t.b.cases, t.month, t.month.m, t.cold)
        ],
        history=read(t.b.cases.READY)["digest"],
        months=read(t.month.m.READY)["digest"],
        **{key: info[key] for key in ("bytes", "model", "adapter", "parameters")},
    )
    if cfg["switch"] != "0\n" or sum(v.stat().st_size for v in files) != cfg["bytes"]:
        raise ValueError("Budget mismatch")
    return cfg, files


def checked(k, panel, path=None):
    cfg = layout(k, panel)[0]
    data = c.load(path or marker(k, panel), cfg)
    prior = None
    if k == pack.RESTORE:
        prior = checked(pack.WIDE, panel)[1]
    elif k == pack.WIDE:
        if panel == t.BOUND:
            prior = t.b.checked(t.u.D)[1]
        else:
            prior = {
                **t.month.checked(t.u.D, t.month.edit.BASE)[1],
                "catalog": e.checked(t.u.D)[1],
            }
    return cfg, data, t.validate(cfg, data, prior)


def run(k, panel):
    dst = marker(k, panel)
    if dst.is_file():
        return checked(k, panel)
    cfg, files = layout(k, panel)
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
    c.save(dst, cfg, data, lambda file: checked(k, panel, file))
    print("Verified complete responses", k, panel, flush=True)


def jobs(panel):
    from campaign import Work

    for k in ORDER:
        needs = [pack.DONE, e.BUILD, t.b.marker(t.u.D), t.month.m.READY]
        if k != pack.WIDE:
            needs.append(marker(pack.WIDE, panel))
        if k == pack.RESTORE:
            needs.extend(marker(key, panel) for key in ORDER[1:-1])
        if panel == t.TRANSFER:
            needs.extend(
                (
                    marker(k, t.BOUND),
                    e.marker(t.u.D),
                    t.month.marker(t.u.D, t.month.edit.BASE),
                )
            )
        yield Work(
            f"budget-{panel}-{k}",
            marker(k, panel),
            (*t.d.CMD[:-1], "dense_budget_trial.py", k, panel),
            tuple(needs),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
