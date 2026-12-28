"""Verify small LoRAs in the deployed runtime, side by side with their merges."""

import argparse
import asyncio
import re
from pathlib import Path

import compact_lora as c
import position_choice as position
import transfer_trial as u
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

e, p, r = c.e, c.p, c.r
MODE = p.quick.MODE
LONG = "deliberating"


def marker(k, mode=MODE):
    if mode not in (MODE, LONG):
        raise ValueError("Unrecognized budget")
    return c.path(k).with_suffix("." + mode + ".json")


def config(k, records, mode=MODE):
    return {
        "edit": records[k]["sha256"],
        "source": p.checked(r.SOURCE)["sha256"],
        "first": p.protocol(r.SOURCE)
        if mode == MODE
        else p.lookup.spec(r.SOURCE, mode),
        "transfer": u.config(r.SOURCE, mode),
        "position": position.design() if mode == MODE else None,
    }


def budgets(log, k, *, adapter=None):
    buffers = e.buffers(log)
    extra = re.findall(r"CUDA0\s+LoRA buffer size\s*=\s*([0-9.]+) MiB", log)
    if (
        set(buffers) != {"model", "compute", "KV"}
        or len(extra) != int(k in c.ADAPTERS if adapter is None else adapter)
        or (extra and not 0 < float(extra[0]) < 100)
    ):
        raise ValueError("Missing runtime costs")
    if extra:
        buffers["adapter"] = float(extra[0])
    return buffers


def score(k, data, mode=MODE):
    cat = read(c.x.h.SNAPSHOT)
    if (
        set(data["buffers"])
        != {"compute", "model", "KV"} | ({"adapter"} if k in c.ADAPTERS else set())
        or not 0 < data["seconds"] < 1e5
    ):
        raise ValueError("Invalid runtime")
    if mode == MODE:
        position.score(data["position"], cat)
    return (
        p.quick.score(data["logic"]) if mode == MODE else None,
        p.rules.score(data["rules"], MODE) if mode == MODE else None,
        p.lookup.score(data["tools"], cat, mode),
        u.score(data["new"], mode, cat),
    )


def checked(k, records, mode=MODE, *, shared=None):
    rec = read(marker(k, mode))
    data = rec["data"]
    expected = (
        config(k, records, mode)
        if shared is None
        else {**shared, "edit": records[k]["sha256"]}
    )
    if rec["digest"] != digest(data) or rec["config"] != expected:
        raise ValueError("Changed results")
    return score(k, data, mode)


async def deploy(k, mode=MODE):
    if k in c.CROSSED:
        import verdict_fit

        records = verdict_fit.checked()
    else:
        records = c.checked(k in c.VARIED)
    cfg = config(k, records, mode)
    adapter = c.path(k) if k in c.ADAPTERS else None
    file = p.path(r.SOURCE) if adapter else c.path(k)
    log = marker(k, mode).with_suffix(".log")

    def verify():
        if checksum(c.path(k)) != cfg["edit"] or (
            adapter and checksum(file) != cfg["source"]
        ):
            raise ValueError("Changed weights")

    verify()
    with (
        log.open("w") as out,
        e.server(
            file,
            str(e.BINS / "llama-server"),
            slots=e.pr.BATCH,
            log=out,
            show_buffers=True,
            context_per_slot=e.pr.CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        e.pr.check_template(client)
        if adapter:
            active = client.request("/lora-adapters")
            if (
                len(active) != 1
                or active[0]["scale"] != 1
                or not Path(active[0]["path"]).samefile(adapter)
            ):
                raise ValueError("Inactive edit")
        engine = e.Student(client, mode, e.pr.BATCH)
        data = (
            await p.evaluate(engine, MODE)
            if mode == MODE
            else {"tools": await p.lookup.evaluate(engine, mode)}
        )
        data["new"] = await u.evaluate(engine, mode)
        if mode == MODE:
            data["position"] = await position.evaluate(engine, mode)
        data["seconds"] = sum(v[-1] for v in engine.engine.calls)
    verify()
    data["buffers"] = budgets(log.read_text(errors="replace"), k)
    expected = score(k, data, mode)
    write(marker(k, mode), {"config": cfg, "data": data, "digest": digest(data)})
    if checked(k, records, mode) != expected:
        raise ValueError("Replay changed")
    print(k, len(expected[-1]["tools"]), len(expected[-1]["pairs"]), flush=True)


def jobs(mode=MODE, *, varied=False, crossed=False):
    from campaign import Work

    if varied and crossed:
        raise ValueError("Specify a single curriculum")
    files, done = (c.VARIED, c.ROTATED) if varied else (c.FILES, c.DONE)
    if crossed:
        import verdict_fit

        files, done = c.CROSSED, verdict_fit.DONE
    for k in files:
        deps = (done, p.marker(r.SOURCE), c.x.h.SNAPSHOT)
        if mode == LONG:
            deps += (
                marker(k, MODE),
                p.lookup.marker(r.SOURCE, LONG),
                p.lookup.marker(p.SOURCE, LONG),
                u.marker("teacher", LONG),
                u.marker(r.SOURCE, LONG),
            )
        yield Work(
            "compact-trial-" + mode + "-" + k,
            marker(k, mode),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "compact_lora_trial.py",
                k,
                mode,
            ),
            deps,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=c.ALL)
    parser.add_argument("mode", choices=(MODE, LONG))
    args = parser.parse_args()
    asyncio.run(deploy(args.key, args.mode))
