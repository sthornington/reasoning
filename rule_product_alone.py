"""Independent exact multiplication after selecting sites on supplied work."""

import random
import re
import sys
import time
from functools import lru_cache

import rule_product_digits as d
import rule_station as s
import rule_stride as stride
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

q = d.q
ROOT = d.f.ROOT / "alone"
FIRST = (s.TEACHER, *d.ROLES, *stride.ARMS)
ARMS = (
    *FIRST,
    *d.trade.ARMS,
    *d.choice.ARMS,
    *d.budget.ARMS,
    *d.local.ARMS,
    *d.handoff.ARMS,
    *d.mix.ARMS,
    *d.center.ARMS,
    *d.contrast.ARMS,
    *d.port.ARMS,
    *d.groups.ARMS,
    *d.gates.ARMS,
    *d.pull.ARMS,
    *d.sites.ARMS,
    *d.slope.ARMS,
    *d.calc.ARMS,
    *d.tradeoff.ARMS,
    *d.paired.ARMS,
    *d.spaces.ARMS,
    *d.math_guard.ARMS,
    *d.compact.ARMS,
    *d.compact_math.ARMS,
)
PARTS = ("replay", "new", "wording")
COUNT = 32
SEED = 391765
WORDS = (
    "What is {} times {}? Give just the integer.",
    "Multiply {} by {}. Return only the integer.",
)


def keys(a, b):
    return {tuple(sorted((a, y))) for y in (b, b + 1)}


@lru_cache(maxsize=1)
def pairs():
    seen = set()
    for task in (*d.ex.cases(), *s.t.c.fresh.panel()[0], *s.t.holdout.panel()[0]):
        if task.domain == "balance":
            a, b, *_ = map(int, re.findall("[0-9]+", task.prompt))
            seen.add(tuple(sorted((a, b))))
    old = q.examples()
    for a, b in old:
        seen.update(keys(a, b))
    pool = [
        (a, b)
        for a in range(12, 60)
        for b in range(10, 29)
        if b % 10 != 9
        and 100 <= a * b < a * (b + 1) < 1000
        and a * b // 100 == a * (b + 1) // 100
    ]
    random.Random(SEED).shuffle(pool)
    new = []
    for a, b in pool:
        if not keys(a, b) & seen:
            new.append((a, b))
            seen.update(keys(a, b))
            if len(new) == COUNT:
                return tuple(old[COUNT:]), tuple(new)
    raise ValueError("Missing independent factors")


def cases():
    replay, new = pairs()
    return [
        ((d.ex.live.DIRECT, WORDS[int(i == 2)].format(a, b + j)), str(a * (b + j)))
        for i, group in enumerate((replay, new, new))
        for a, b in group
        for j in (0, 1)
    ]


def modes(arm):
    return s.MODES if arm == s.TEACHER else ("direct",)


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Unregistered copy")
    return ROOT / (arm + ".json")


def jobs(roles=ARMS):
    from campaign import Work

    for arm in roles:
        need = [d.study(arm).DONE]
        if arm == s.TEACHER:
            launch = (".local/research-tools/bin/python", "-u")
        else:
            launch = s.t.job(arm, "direct").command[:-3]
            need.append(marker(s.TEACHER))
            if arm not in (
                *d.choice.ARMS,
                *d.budget.ARMS,
                *d.local.ARMS,
                *d.handoff.ARMS,
                *d.mix.ARMS,
                *d.center.ARMS,
                *d.contrast.ARMS,
                *d.port.ARMS,
                *d.groups.ARMS,
                *d.gates.ARMS,
                *d.pull.ARMS,
                *d.sites.ARMS,
                *d.slope.ARMS,
                *d.calc.ARMS,
                *d.tradeoff.ARMS,
                *d.paired.ARMS,
                *d.spaces.ARMS,
                *d.math_guard.ARMS,
                *d.compact.ARMS,
                *d.compact_math.ARMS,
            ):
                need.append(stride.DONE if arm in stride.ARMS else d.marker(arm))
        yield Work(
            "rule-product-alone-" + arm,
            marker(arm),
            (*launch, "rule_product_alone.py", arm),
            tuple(need),
        )


def paths(arm):
    if arm in d.study(arm).ARMS:
        return d.study(arm).model(arm), d.study(arm).path(arm)
    return stride.cpu.files(arm)


def config(arm):
    marker(arm)
    batch = 24 if arm == s.TEACHER else d.ex.live.BATCH
    cfg = {
        "version": 1,
        "questions": digest(cases()),
        "arm": arm,
        "batch": batch,
        "limits": {k: s.e.pr.MODES[k] for k in modes(arm)},
    }
    if arm == s.TEACHER:
        return {**cfg, "model": s.e.rev.fingerprint(s.TEACHER)}
    if arm in stride.ARMS:
        plan = s.t.config(arm, "direct")
    else:
        plan = d.config(arm)
    return {
        **cfg,
        "model": plan["model"],
        "adapter": plan["adapter"],
        "engine": checksum(d.ex.steps.m.layer_trial.runtime.SERVER),
    }


def evaluate(engine, limit):
    inputs = [x for x, _ in cases()]
    start = time.monotonic()
    replies = engine.generate(inputs, limit)
    elapsed = time.monotonic() - start
    return {"seconds": elapsed, "replies": [list(r) for r in replies]}


def scores(record, limit):
    if not 0 < record["seconds"] < 1e6:
        raise ValueError("Invalid inference costs")
    flags = []
    for (_, target), (text, n, done) in zip(cases(), record["replies"], strict=True):
        if (
            type(n) is not int
            or not 0 < n <= limit
            or type(done) is not bool
            or not isinstance(text, str)
        ):
            raise ValueError("Invalid completion")
        flags.append(done and text.strip() == target)
    if len(flags) != 6 * COUNT:
        raise ValueError("Incomplete test")
    result = {}
    for i, k in enumerate(PARTS):
        v = flags[2 * COUNT * i : 2 * COUNT * (i + 1)]
        result[k] = {j for j, hit in enumerate(v) if hit}
        result[k + " pairs"] = {j for j in range(COUNT) if v[2 * j] and v[2 * j + 1]}
    result["both wordings"] = result["new pairs"] & result["wording pairs"]
    return result


def checked(arm, path=None):
    doc = read(path or marker(arm))
    cfg = config(arm)
    data = doc["data"]
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or set(data["runs"]) != set(modes(arm))
    ):
        raise ValueError("Changed independent test")
    if arm != s.TEACHER:
        s.validate_buffers(data["buffers"])
    return {
        mode: scores(rec, cfg["limits"][mode]) for mode, rec in data["runs"].items()
    }, data


def run(arm):
    ROOT.mkdir(parents=True, exist_ok=True)
    file = marker(arm)
    cfg = config(arm)
    data = {"runs": {}}
    if arm == s.TEACHER:
        from tool_names import run_session

        async def compare(engine, name, meta):
            if name != arm or meta != cfg:
                raise ValueError("Wrong teacher")
            for mode, limit in cfg["limits"].items():
                rec = evaluate(engine, limit)
                scores(rec, limit)
                data["runs"][mode] = rec
                print("Verified teacher products", mode, flush=True)

        run_session(
            arm,
            cfg,
            compare,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    else:
        checked(s.TEACHER)
        log = file.with_suffix(".log")
        with d.ex.steps.server(*paths(arm), log, cfg) as backend:
            engine = s.e.Student(backend.client, "direct", cfg["batch"])
            data["runs"]["direct"] = evaluate(engine, cfg["limits"]["direct"])
        data["buffers"] = s.t.live.criterion.t.budgets(
            log.read_text(errors="replace"), arm, adapter=True
        )
    tmp = file.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    results, _ = checked(arm, tmp)
    tmp.replace(file)
    for mode, v in results.items():
        print(
            "Verified independent products",
            arm,
            mode,
            {k: len(z) for k, z in v.items()},
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1])
