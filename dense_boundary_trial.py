"""Compare complete responses to matched evidence on disk and the 120B model."""

import math
import subprocess
import sys
import time
from pathlib import Path

import dense_boundary_cases as cases
import dense_card_engine as e
import dense_number_pack as pack
from binding_portable import checksum
from width_study import read

u, n, c = pack.u, pack.n, pack.c
TEACHER = "teacher"
RESET = "reopen"
ORDER = (*pack.ORDER, RESET)
BUDGETS = (24, 768)


def marker(arm):
    if arm not in (*ORDER, TEACHER):
        raise ValueError("Unknown trial")
    return cases.ROOT / (arm + ".json")


def setup(arm):
    cfg = {
        **cases.cfg(),
        "tokens": read(cases.READY)["digest"],
        "trial": checksum(Path(__file__)),
        "parser": checksum(Path(n.d.e.task.__file__)),
        "arm": arm,
    }
    if arm == TEACHER:
        cfg.update(
            model=n.d.e.rev.fingerprint("teacher"),
            budgets=list(BUDGETS),
            runtime=[
                checksum(Path(k))
                for k in (
                    "infer.py",
                    "evidence_choice.py",
                    "teach_large.py",
                    "vllm-run",
                )
            ],
        )
        return cfg, ()
    name = u.D if arm == RESET else arm
    rec, files = pack.verify(name)
    cfg.update(
        model=rec["model"],
        adapter=rec["adapter"],
        parameters=rec["parameters"],
        bytes=rec["bytes"],
        owner=rec.get("owner", name),
        build=e.built(),
        runtime=e.runtime(),
        engine=checksum(Path(e.__file__)),
        template=checksum(Path(e.mac_core.__file__)),
        budgets=[24],
    )
    return cfg, files


def prompts():
    return [(q["system"], q["user"]) for q in cases.cases()]


def validate(cfg, data, reference=None):
    teacher = cfg["arm"] == TEACHER
    orders = ("24", "768") if teacher else e.ORDERS
    if set(data["trials"]) != set(orders):
        raise ValueError("Missing runs")
    if not teacher:
        costs = data["buffers"]
        if set(costs) != {"model", "adapter", "KV", "compute"} or not all(
            math.isfinite(v) and v > 0 for v in costs.values()
        ):
            raise ValueError("Invalid costs")
    hits = {}
    for order in orders:
        rec = data["trials"][order]
        rows = rec["rows"]
        limit = int(order) if teacher else 24
        if not 0 < rec["seconds"] < 1e5 or rec["tokens"] != sum(v[1] for v in rows):
            raise ValueError("Invalid runtime")
        hits[order] = cases.assess(rows, limit)
    if not teacher:
        rows = data["trials"][orders[0]]["rows"]
        if data["trials"][orders[1]]["rows"] != rows:
            raise ValueError("Order changed actions")
        if reference is not None and reference != rows:
            raise ValueError("Physical replay changed a response")
    return hits


def checked(arm, path=None):
    cfg = setup(arm)[0]
    data = c.load(path or marker(arm), cfg)
    prior = None
    if arm != TEACHER:
        owner = cfg["owner"]
        if owner != arm and owner in ORDER:
            ref = c.load(marker(owner), setup(owner)[0])
            prior = ref["trials"][e.ORDERS[0]]["rows"]
    return cfg, data, validate(cfg, data, prior)


def trial(model, requests, budget):
    start = time.perf_counter()
    responses = model.generate(requests, budget)
    seconds = time.perf_counter() - start
    rows = [list(x) for x in responses]
    cases.assess(rows, budget)
    return {"rows": rows, "seconds": seconds, "tokens": sum(r[1] for r in rows)}


async def teach(engine, name, cfg):
    if name != TEACHER or cfg != setup(name)[0]:
        raise ValueError("Unregistered teacher")
    data = {"trials": {}}
    requests = prompts()
    for budget in BUDGETS:
        data["trials"][str(budget)] = trial(engine, requests, budget)
        print("Verified teacher outputs", budget, flush=True)
    validate(cfg, data)
    c.save(marker(name), cfg, data, lambda path: checked(name, path))


def student(arm, cfg, files, xs):
    dst = marker(arm)
    log = dst.with_suffix(".log")
    requests = prompts()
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
            runner = e.Engine(proc, "0\n")
            if any(
                runner.tokens(*q) != prefix
                for q, (prefix, _) in zip(requests, xs, strict=True)
            ):
                raise ValueError("Wrong deployed tokens")
            data = {"trials": {}}
            for order in e.ORDERS:
                model = e.Policy(runner, e.STATIC, order)
                data["trials"][order] = trial(model, requests, 24)
            runner.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Native shutdown failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong deployment")
    data["buffers"] = e.t.p.budgets(text, e.t.b.DUAL, adapter=True)
    hits = validate(cfg, data)
    c.save(dst, cfg, data, lambda path: checked(arm, path))
    print(
        "Verified", arm, "complete groups", len(hits[e.ORDERS[0]]["groups"]), flush=True
    )


def run(arm):
    if marker(arm).exists():
        return checked(arm)
    xs = cases.checked()
    cfg, files = setup(arm)
    if arm == TEACHER:
        from tool_names import run_session

        run_session(
            arm,
            cfg,
            teach,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    else:
        student(arm, cfg, files, xs)


def jobs():
    from campaign import Work

    yield Work(
        "boundary-histories",
        cases.READY,
        ("./torch-run", "dense_boundary_cases.py"),
        (n.INPUTS,),
    )
    py = (".local/research-tools/bin/python", "-u")
    yield Work(
        "boundary-teacher",
        marker(TEACHER),
        (*py, "dense_boundary_trial.py", TEACHER),
        (cases.READY,),
    )
    cmd = (*n.m.rank.g.c.d.job().command[:-2], "dense_boundary_trial.py")
    for j, arm in enumerate(ORDER):
        needs = [cases.READY, e.BUILD, u.DONE]
        if arm in n.METHODS:
            needs.extend((pack.TEST, *(marker(k) for k in ORDER[:j])))
        if arm == RESET:
            needs.extend(marker(k) for k in ORDER[:j])
        yield Work("boundary-" + arm, marker(arm), (*cmd, arm), tuple(needs))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
