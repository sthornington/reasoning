"""Short rule evaluations on the actual unassisted teacher and GGUF deployments."""

import argparse
import math
import time

import rule_switch as r
from compact_lora_trial import budgets
from inquiry import write
from skills_probe import digest
from width_study import read

live = r.live
LIMIT = 24


def marker(k):
    if k not in r.MODELS:
        raise ValueError("Unknown deployment")
    return r.ROOT / "direct" / (k + ".json")


def spec(k):
    plan = r.spec(k)
    plan.pop("work_signatures", None)
    ids = r.cached("eval", "direct")
    req = r.prompts("eval")
    return {
        **plan,
        "inputs": digest((req, [ids[p] for p in req])),
        "mode": "direct",
        "budget": LIMIT,
        "controller": [],
    }


def collect(k, engine, qs, batch, *, requests=None):
    if requests is None:
        requests = [(live.DIRECT, q.prompt) for q in qs]
    elif len(requests) != len(qs) or any(
        text != q.prompt for (_, text), q in zip(requests, qs, strict=True)
    ):
        raise ValueError("Misaligned prompt instructions")
    rows = []
    start = time.monotonic()
    for i in range(0, len(qs), batch):
        group = qs[i : i + batch]
        outputs = engine.generate(requests[i : i + batch], LIMIT)
        for q, (text, n, done) in zip(group, outputs, strict=True):
            guess = text.strip() if done else ""
            rows.append(
                {
                    "uid": q.uid,
                    "domain": q.domain,
                    "pred": guess,
                    "length": n + int(k != "teacher" and done),
                    "done": done,
                    "correct": done and guess.casefold() == q.answer.casefold(),
                }
            )
    return {
        "rows": rows,
        "digest": digest(qs),
        "seconds": time.monotonic() - start,
        "buffers": {},
    }


def validate(data, plan, qs):
    if data["plan"] != plan or data["checksum"] != digest(
        {k: v for k, v in data.items() if k != "checksum"}
    ):
        raise ValueError("Changed direct answers")
    hits = live.scores(data, qs)
    for q, v in zip(qs, data["rows"], strict=True):
        if (
            q.uid != v["uid"]
            or not 0 < v["length"] <= LIMIT
            or (not v["done"] and v["pred"])
        ):
            raise ValueError("Invalid reply")
    fields = set() if plan["role"] == "teacher" else {"model", "KV", "compute"}
    if "adapter" in plan:
        fields.add("adapter")
    if fields != data["buffers"].keys() or any(
        not 0 < x < math.inf for x in [*data["buffers"].values(), data["seconds"]]
    ):
        raise ValueError("Invalid runtime cost")
    return data, hits


def checked(k):
    return validate(read(marker(k)), spec(k), r.validate_cases()["eval"])


def student(k, cfg, qs, *, token_ids=None, output=None, requests=None):
    path = (
        r.cp.t.b.o.path(r.cp.t.b.SOURCE)
        if k == r.INTACT
        else r.cp.t.path(k if k in r.PHYSICAL else r.BASE)
    )
    adapter = None
    if k in r.ALL:
        import rule_fit

        adapter = rule_fit.path(k)

    def verify():
        if live.checksum(path) != cfg["model"] or (
            adapter and live.checksum(adapter) != cfg["adapter"]
        ):
            raise ValueError("Wrong physical files")

    verify()
    log = (marker(k) if output is None else output).with_suffix(".log")
    log.parent.mkdir(exist_ok=True, parents=True)
    batch = cfg["batch"]
    with (
        log.open("w") as out,
        live.server(
            path,
            str(live.BINS / "llama-server"),
            slots=batch,
            log=out,
            show_buffers=True,
            context_per_slot=live.pr.CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        live.pr.check_template(client)
        if adapter:
            live.verify_adapter(client, adapter)
        engine = live.pr.Portable(client, batch, "direct")
        engine.ids = r.cached("eval", "direct") if token_ids is None else token_ids
        data = collect(k, engine, qs, batch, requests=requests)
        if adapter:
            live.verify_adapter(client, adapter)
    verify()
    data["buffers"] = budgets(log.read_text(errors="replace"), k, adapter=bool(adapter))
    return data


def run(k, *, teacher_engine=None):
    qs = r.validate_cases()["eval"]
    cfg = spec(k)
    if k == "teacher":
        from teach_large import LargeTeacher

        engine = (
            teacher_engine
            if teacher_engine is not None
            else LargeTeacher(context=1536, memory_fraction=0.695)
        )
        previous = engine.thinking
        try:
            engine.thinking = False
            data = collect(k, engine, qs, cfg["batch"])
        finally:
            engine.thinking = previous
    else:
        if teacher_engine is not None:
            raise ValueError("Cannot use the reference to answer a student trial")
        data = student(k, cfg, qs)
    data["plan"] = cfg
    data["checksum"] = digest(data)
    validate(data, spec(k), qs)
    write(marker(k), data)
    print(k, sum(checked(k)[1].values()), flush=True)


def job(k):
    from campaign import Work

    deps = [r.INPUTS]
    if k == "teacher":
        cmd = ("./vllm-run", "memory_watch.py")
    else:
        cmd = ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
        deps.append(marker("teacher"))
        if k == r.BASE:
            deps.append(r.cp.w.DONE)
        if k in r.PHYSICAL:
            deps.extend([r.cp.t.receipt(k), marker(r.BASE)])
        if k in r.ALL:
            import rule_fit

            deps.extend([rule_fit.marker(k), marker(r.BASE)])
    return Work("rule-direct-" + k, marker(k), (*cmd, "rule_direct.py", k), tuple(deps))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=r.MODELS)
    run(cli.parse_args().role)
