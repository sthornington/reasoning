"""Fresh cross-domain transfer with the same offline tools and matched limits."""

import asyncio
import math
import sys
import time

import rule_station_data as d
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, e = d.t, d.e
TEACHER = "teacher"
MODES = ("direct", "deliberating")
ARMS = ("during", "shield", t.keep.PARENT, *t.keep.ARMS)
CONTROL = t.card.ARMS[1]


def roles(mode):
    if mode not in MODES:
        raise ValueError("Unknown generation mode")
    return (TEACHER, *ARMS, *((CONTROL,) if mode == "direct" else ()))


def marker(arm, mode):
    if arm not in roles(mode):
        raise ValueError("Unregistered deployment")
    return d.ROOT / f"{arm}-{mode}.json"


def preparation():
    from campaign import Work

    return Work(
        "station-draw",
        d.READY,
        (".local/research-tools/bin/python", "-u", "rule_station.py", "prepare"),
        (t.keep.DONE,),
    )


def job(arm, mode):
    from campaign import Work

    deps = [d.READY]
    if mode == "deliberating":
        deps.append(marker(arm, "direct"))
    if arm == TEACHER:
        # The isolated teacher worker acquires the GPU lock itself.
        launch = (".local/research-tools/bin/python", "-u")
    else:
        launch = t.job(arm, "direct").command[:-3]
        deps.extend([marker(TEACHER, mode), t.marker(arm, "direct")])
    return Work(
        f"station-{arm}-{mode}",
        marker(arm, mode),
        (*launch, "rule_station.py", arm, mode),
        tuple(deps),
    )


def jobs(mode):
    for arm in roles(mode):
        yield job(arm, mode)


def paths(arm):
    if arm not in (*ARMS, CONTROL):
        raise ValueError("Unknown student")
    study, _ = t.family(arm)
    model = (
        t.narrow.MODEL
        if study in t.WIDTH_STUDIES
        else t.anchor.m.layer_trial.file_info(t.anchor.MODEL)[0]
    )
    return model, study.path(arm)


def config(arm, mode):
    marker(arm, mode)
    seal = d.seal(d.load())
    if read(d.READY) != {"seal": seal}:
        raise ValueError("Unverified registry")
    cfg = {
        "version": 1,
        "seal": seal,
        "role": arm,
        "mode": mode,
        "budget": e.pr.MODES[mode],
    }
    if arm == TEACHER:
        return {**cfg, "model": e.rev.fingerprint(TEACHER), "batch": 24}
    plan = t.config(arm, "direct")
    return {
        **cfg,
        "model": plan["model"],
        "adapter": plan["adapter"],
        "batch": plan["batch"],
        "runtime": plan["runtime"],
        "guidance": digest(e.guidance() if mode == "deliberating" else ""),
    }


async def evaluate(engine, mode, book, call):
    limit = e.pr.MODES[mode]
    cases = d.panel(book)
    items = [{"uid": q["uid"], "actions": [], "sources": []} for q in cases]
    active = list(range(len(items)))
    elapsed = 0
    for step in range(3):
        if not active:
            break
        requests = [
            d.render(cases[i], book, [a[:2] for a in items[i]["actions"]])
            for i in active
        ]
        start = time.monotonic()
        replies = engine.generate(requests, limit)
        elapsed += time.monotonic() - start
        more = []
        for i, (text, n, done) in zip(active, replies, strict=True):
            kind, key = e.parse(text, done, book)
            items[i]["actions"].append([kind, key, n])
            if step < 2 and kind in ("facts", "web"):
                items[i]["sources"].append(await d.lookup(book, call, kind, key))
                more.append(i)
        print("Verified decision turn", step + 1, len(active), flush=True)
        active = more
    return {"rows": items, "seconds": elapsed}


async def collect(engine, mode):
    from mcp_client import connect

    book = d.load()
    async with connect(stations=True) as call:
        return await evaluate(engine, mode, book, call)


def score(data, mode, book):
    qs = d.panel(book)
    if not 0 < data["seconds"] < 1e6:
        raise ValueError("Missing inference time")
    tally = d.g.score(
        data["rows"], mode, cases=qs, directory=book, catalog=book.catalog
    )
    for r in data["rows"]:
        expected = [
            digest({"text": d.text(book, k, v)})
            for k, v, _ in r["actions"][:2]
            if k in ("facts", "web")
        ]
        if expected != r["sources"]:
            raise ValueError("Missing or incorrect evidence")
    full = tally["minimal"]
    groups = {
        "Searches": (120, full),
        "Opening": (120, tally["first"]),
        "No sources": (24, {item for item in full if item[1] == "neither"}),
        "Enough after registry": (
            24,
            {item for item in full if item[1] == "measurement"},
        ),
        "Search pairs": (60, tally["pairs"]),
        "Reading": (24, tally["reading"]),
        "Reading pairs": (
            12,
            {
                name
                for name, c, up in tally["reading"]
                if up and (name, c, False) in tally["reading"]
            },
        ),
        "Correct allowing extra": (120, tally["correct"]),
    }
    if any(len(keys) > n for n, keys in groups.values()):
        raise ValueError("Too many successes")
    return groups


def validate_buffers(buf):
    if (
        set(buf) != {"KV", "compute", "model", "adapter"}
        or any(not 0 < v < 1e5 for v in buf.values())
        or not math.isfinite(sum(buf.values()))
    ):
        raise ValueError("Missing runtime costs")


def checked(arm, mode, file=None):
    doc = read(file or marker(arm, mode))
    cfg = config(arm, mode)
    data = doc["data"]
    if cfg != doc["config"] or digest(data) != doc["digest"]:
        raise ValueError("Changed deployment or evidence")
    if arm != TEACHER:
        validate_buffers(data["buffers"])
    return score(data, mode, d.load()), data


def save(cfg, data):
    arm, mode = cfg["role"], cfg["mode"]
    dst = marker(arm, mode)
    tmp = dst.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    results, _ = checked(arm, mode, tmp)
    tmp.replace(dst)
    print(
        "Verified", arm, mode, {k: len(v) for k, (_, v) in results.items()}, flush=True
    )


async def teacher(engine, name, cfg):
    if name != TEACHER:
        raise ValueError("Expected teacher")
    save(cfg, await collect(engine, cfg["mode"]))


def run(arm, mode):
    cfg = config(arm, mode)
    if arm == TEACHER:
        from tool_names import run_session

        run_session(
            arm,
            cfg,
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
        checked(arm, mode)
        return
    model, adapter = paths(arm)

    def verify():
        if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Changed files")

    verify()
    log = marker(arm, mode).with_suffix(".log")
    with (
        log.open("w") as stream,
        e.server(
            model,
            str(t.c.m.runtime.SERVER),
            slots=cfg["batch"],
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        e.pr.check_template(client)
        t.live.criterion.verify_adapter(client, adapter)
        runner = e.Student(client, mode, cfg["batch"])
        data = asyncio.run(collect(runner, mode))
    data["buffers"] = t.live.criterion.t.budgets(
        log.read_text(errors="replace"), arm, adapter=True
    )
    verify()
    save(cfg, data)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        asyncio.run(d.prepare())
    else:
        run(*sys.argv[1:])
