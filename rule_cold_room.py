"""Evaluate sealed decision reversals, missing evidence and irrelevant reports."""

import asyncio
import math
import secrets
import sys
import time
from collections import defaultdict

import rule_cold_room_data as d
import rule_station as station
import rule_transfer_fork as fork
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

e, t, w = station.e, station.t, fork.w
TEACHER = "teacher"
EARLY = ("during", "half-high", t.slope.ARMS[0], t.tradeoff.ARMS[2], *t.paired.ARMS[:2])
LATER = (
    t.tradeoff.ARMS[0],
    t.tradeoff.ARMS[1],
    t.tradeoff.ARMS[3],
    t.slope.ARMS[1],
    t.contrast.ARMS[0],
    "plain",
    *t.paired.ARMS[2:],
)
STUDENTS = (*EARLY, *LATER)
ROLES = (TEACHER, *STUDENTS)
MODES = ("direct", "deliberating", "first")
LAUNCH = (".local/research-tools/bin/python", "-u")


def marker(arm):
    if arm not in ROLES:
        raise ValueError("Unknown sensor deployment")
    return d.ROOT / (arm + ".json")


def prepare_job():
    from campaign import Work

    return Work(
        "cold-room-seal",
        d.READY,
        (*LAUNCH, "rule_cold_room.py", "prepare"),
        tuple(t.marker(k, "direct") for k in STUDENTS),
    )


def job(arm):
    from campaign import Work

    deps = [d.READY]
    cmd = LAUNCH
    if arm != TEACHER:
        deps.extend([marker(TEACHER), t.marker(arm, "direct")])
        cmd = t.job(arm, "direct").command[:-3]
    return Work(
        "cold-room-" + arm, marker(arm), (*cmd, "rule_cold_room.py", arm), tuple(deps)
    )


def identity(arm):
    if arm == TEACHER:
        return {"model": e.rev.fingerprint(TEACHER), "batch": 24}
    plan = t.config(arm, "direct")
    return {k: plan[k] for k in ("model", "adapter", "batch", "runtime")}


def verify_files(arm, info):
    model, adapter = w.files(arm)
    if checksum(model) != info["model"] or checksum(adapter) != info["adapter"]:
        raise ValueError("Wrong exported weights")


def verify(arm, info):
    if identity(arm) != {k: info[k] for k in ("model", "adapter", "batch", "runtime")}:
        raise ValueError("Deployment changed since the draw")
    verify_files(arm, info)


async def prepare():
    from mcp_client import connect

    d.ROOT.mkdir(parents=True, exist_ok=True)
    with e.rev.report_identifiers():
        identities = {k: identity(k) for k in ROLES}
    for k in STUDENTS:
        verify_files(k, identities[k])
    if not d.DRAW.exists():
        seed = secrets.randbits(64)
        write(
            d.DRAW, {"seed": seed, "seal": d.seal(d.draw(seed)), "models": identities}
        )
    book = d.load()
    if read(d.DRAW)["models"] != identities:
        raise ValueError("The draw belongs to different models")
    async with connect(sensors=True) as call:
        for lot, r in book.items():
            await d.lookup(call, d.Case(lot, "pass", "search"), r, "FACT", lot)
            for state in d.STATES:
                await d.lookup(call, d.Case(lot, state, "sheet"), r, "WEB", r["test"])
    write(d.READY, {"seal": d.seal(book), "models": identities})
    print("Verified 16 sheets, 64 bulletins and 192 decisions", flush=True)


def config(arm):
    marker(arm)
    ready = read(d.READY)
    if (
        ready["seal"] != d.seal(d.load())
        or ready["models"] != read(d.DRAW)["models"]
        or set(ready["models"]) != set(ROLES)
    ):
        raise ValueError("Changed draw or deployment roster")
    return {
        "version": 1,
        "role": arm,
        "seal": ready["seal"],
        **ready["models"][arm],
        "modes": list(MODES[:2] if arm == TEACHER else MODES),
        "budgets": dict(e.pr.MODES),
        "cut": fork.r.CAP,
        "guidance": None if arm == TEACHER else digest(e.guidance()),
    }


def source_id(case, rec, verb, key):
    return digest({"text": d.source(rec, case, verb, key)})


async def collect(engine, book, limit, call):
    panel = d.cases(book)
    rows = [
        {
            "uid": case.uid,
            "actions": [],
            "sources": [
                source_id(case, book[case.lot], k, v)
                for k, v in d.shown(case, book[case.lot])
            ],
        }
        for case in panel
    ]
    active = list(range(len(rows)))
    seconds = 0
    for step in range(3):
        if not active:
            break
        requests = defaultdict(list)
        for i in active:
            case = panel[i]
            history = [v[:2] for v in rows[i]["actions"]]
            requests[d.render(case, book[case.lot], history)].append(i)
        start = time.monotonic()
        outputs = engine.generate(list(requests), limit)
        seconds += time.monotonic() - start
        again = []
        for ids, (text, n, done) in zip(requests.values(), outputs, strict=True):
            kind, key = d.parse(text, done)
            for i in ids:
                case = panel[i]
                rows[i]["actions"].append([kind, key, n])
                if step < 2 and kind in ("FACT", "WEB"):
                    item = await d.lookup(call, case, book[case.lot], kind, key)
                    rows[i]["sources"].append(item)
                    again.append(i)
        print(
            "Sensor turn", step + 1, len(active), "distinct", len(requests), flush=True
        )
        active = sorted(again)
    return {"rows": rows, "seconds": seconds}


def grade(case, rec, row, limit, observed):
    actions = row["actions"]
    if row["uid"] != case.uid or not 1 <= len(actions) <= 3:
        raise ValueError("Wrong decision history")
    history = []
    sources = [source_id(case, rec, k, v) for k, v in d.shown(case, rec)]
    for j, action in enumerate(actions):
        k, v, n = action
        if type(n) is not int or not 1 <= n <= limit or (k == "cutoff" and n != limit):
            raise ValueError("Invalid token accounting")
        request = d.render(case, rec, history)
        if observed.setdefault(request, action) != action:
            raise ValueError("Identical available evidence produced different outputs")
        if k in ("FACT", "WEB"):
            if d.parse(k + " " + v, True) != (k, v) or (
                j < 2 and j + 1 == len(actions)
            ):
                raise ValueError("Invalid or truncated lookup")
            if j < 2:
                sources.append(source_id(case, rec, k, v))
                history.append((k, v))
        elif j + 1 < len(actions) or k not in ("final", "format", "cutoff", "invalid"):
            raise ValueError("Unknown action or continued after verdict")
        elif (
            (k == "final" and d.parse(v, True) != (k, v))
            or (k == "format" and v not in d.DECISIONS)
            or (k in ("invalid", "cutoff") and v)
        ):
            raise ValueError("Invalid recorded answer")
    if row["sources"] != sources:
        raise ValueError("Source mismatch")
    needed = d.required(case, rec)
    expected = d.answer(rec, case.state)
    has = set(needed) <= set(history)
    verdict = v.split()[0] if k in ("final", "format") else ""
    match = verdict == expected.split()[0]
    correct = has and k == "final" and v == expected
    return {
        "strict": correct and history == needed,
        "grounded": correct,
        "opening": tuple(actions[0][:2]) == needed[0]
        if needed
        else actions[0][0] == "final",
        "evidence": has,
        "choice": match,
        "format": k == "final",
        "unsupported": bool(verdict)
        and verdict != "UNKNOWN"
        and (not has or case.state == "withdrawn"),
        "cutoff": k == "cutoff",
    }


def score(book, record, limit):
    if not (0 < record["seconds"] < 1e6 and math.isfinite(record["seconds"])):
        raise ValueError("Missing elapsed time")
    observed = {}
    return {
        case: grade(case, book[case.lot], item, limit, observed)
        for case, item in zip(d.cases(book), record["rows"], strict=True)
    }


def expansion(book, flags):
    prompts = [d.render(case, book[case.lot], []) for case in d.cases(book)]
    table = dict(zip(dict.fromkeys(prompts), flags, strict=True))
    if any(type(v) is not bool for v in flags):
        raise ValueError("Missing first-reply treatments")
    return [table[p] for p in prompts]


def checked(arm, path=None):
    record = read(path or marker(arm))
    cfg = config(arm)
    data = record["data"]
    if (
        cfg != record["config"]
        or record["digest"] != digest(data)
        or set(data["runs"]) != set(cfg["modes"])
    ):
        raise ValueError("Changed evaluation")
    book = d.load()
    runs = data["runs"]
    if arm != TEACHER:
        station.validate_buffers(data["buffers"])
        fork.validate_rows(
            runs["deliberating"]["rows"],
            runs["first"]["rows"],
            expansion(book, data["openings"]),
        )
    return {
        k: score(book, v, cfg["budgets"]["direct" if k == "direct" else "deliberating"])
        for k, v in runs.items()
    }, data


def save(cfg, data):
    dst = marker(cfg["role"])
    tmp = dst.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    scores, _ = checked(cfg["role"], tmp)
    tmp.replace(dst)
    print(
        "Verified sensor decisions",
        cfg["role"],
        {
            k: sum(item["strict"] for item in records.values())
            for k, records in scores.items()
        },
        flush=True,
    )


async def teacher(engine, arm, cfg):
    from mcp_client import connect

    if arm != TEACHER:
        raise ValueError("Expected teacher")
    book = d.load()
    async with connect(sensors=True) as call:
        runs = {
            mode: await collect(engine, book, cfg["budgets"][mode], call)
            for mode in cfg["modes"]
        }
    save(cfg, {"runs": runs})


async def student(client, cfg):
    from mcp_client import connect

    tape = fork.Tape()
    runs = {}
    book = d.load()
    async with connect(sensors=True) as call:
        for mode in cfg["modes"]:
            direct = mode == "direct"
            budget = cfg["budgets"]["direct" if direct else "deliberating"]
            engine = e.Student(
                client, "direct" if direct else "deliberating", cfg["batch"]
            )
            if not direct:
                cls = fork.Record if mode == "deliberating" else fork.Branch
                engine.engine = cls(client, cfg["batch"], tape)
            runs[mode] = await collect(engine, book, budget, call)
    return {"runs": runs, "openings": tape.forked}


def run(arm):
    cfg = config(arm)
    if arm == TEACHER:
        from tool_names import run_session

        if cfg["model"] != identity(TEACHER)["model"]:
            raise ValueError("Changed teacher")
        run_session(
            arm,
            cfg,
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
        checked(arm)
        return
    verify(arm, cfg)
    model, adapter = w.files(arm)
    log = marker(arm).with_suffix(".log")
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
        data = asyncio.run(student(client, cfg))
    data["buffers"] = t.live.criterion.t.budgets(
        log.read_text(errors="replace"), arm, adapter=True
    )
    verify(arm, cfg)
    save(cfg, data)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        asyncio.run(prepare())
    else:
        run(sys.argv[1])
