"""Isolate lost computation from reading out a result under a physical width cut."""

import re
import sys
from functools import lru_cache

import rule_anchor_narrow as narrow
import rule_recover_steps as steps
import writer_cross as replay
from binding_portable import checksum
from inquiry import write
from skills_probe import Case, digest
from width_study import read

live = steps.live
ROOT = narrow.ROOT / "exchange"
INPUTS = ROOT / "inputs.json"
PIN = "71d118319b18c257fc190f67ab1b5bf67b9c82b567bb3fd776f009b46ea11c2f"
FAMILIES = 12
SIZE = 4 * FAMILIES
SPLITS = ("fit", "eval")
SEEDS = (719205, 719206)
ROLES = ("during", "shield")
MODES = ("full", "matched", "earlier", "final")
ALTER = {"matched": 0, "earlier": 2, "final": 1}
COUNT = 2 * SIZE


def family(q, source, index):
    items = list(re.finditer(r"\d+", q.prompt))
    a, b, f, *tail = [int(v[0]) for v in items]
    late = tail[-1]
    if len(items) != 7 or a * b - f - sum(tail) != int(q.answer):
        raise ValueError("Invalid arithmetic")
    if any(v % 10 == 9 for v in (f, late)) or int(q.answer) < 3:
        return []
    start, end = items[2], items[-1]
    group = []
    for earlier, final in ((0, 0), (0, 1), (1, 0), (1, 1)):
        text = (
            q.prompt[: start.start()]
            + str(f + earlier)
            + q.prompt[start.end() : end.start()]
            + str(late + final)
            + q.prompt[end.end() :]
        )
        group.append(
            Case(
                f"{source}-{index}-{earlier}{final}",
                "balance",
                text,
                str(int(q.answer) - earlier - final),
            )
        )
    return group


@lru_cache(maxsize=1)
def cases():
    import rule_anchor_trial as t

    output = []
    for seed, source in zip(SEEDS, SPLITS, strict=True):
        qs = [
            q
            for q in live.panel(seed, source, dict.fromkeys(live.KINDS, 4))
            if q.domain == "balance"
        ]
        rows = []
        for q in qs[::2]:
            rows.extend(family(q, source, len(rows) // 4))
            if len(rows) == SIZE:
                break
        if len(rows) != SIZE:
            raise ValueError("Incomplete factorial design")
        output.extend(rows)
    exclude = {q.prompt for suite in (t.c.fresh, t.holdout) for q in suite.panel()[0]}
    if len({q.prompt for q in output} - exclude) != COUNT:
        raise ValueError("Repeated case")
    return tuple(output)


def ordered(data):
    prompts = live.pr.prompts(cases(), [])
    ids = data["ids"]
    if data["digest"] != PIN or digest((prompts, ids)) != PIN:
        raise ValueError("Unrecognized arithmetic requests")
    bank = dict(zip(prompts, ids, strict=True))
    values = [bank[live.DIRECT, q.prompt] for q in cases()]
    if len({tuple(p) for p in values}) != COUNT or any(
        p[-1] != 34 or len(p) + live.BUDGET >= live.pr.CONTEXT for p in values
    ):
        raise ValueError("Bad prompt width")
    for i, p in enumerate(values):
        for bit in (1, 2):
            if sum(x != y for x, y in zip(p, values[i ^ bit], strict=True)) != 1:
                raise ValueError("Unmatched perturbation")
    return values


def prepare():
    import rule_anchor_trial as t

    record = t.c.repeat.tokenize((cases(), []))
    print("Arithmetic token digest", record["digest"])
    values = ordered(record)
    prior = {tuple(p) for _, batch in steps.fit.lessons.checked(True) for p, _ in batch}
    if any(tuple(p) in prior for p in values):
        raise ValueError("Repeated training input")
    write(INPUTS, record)
    ordered(read(INPUTS))
    print("Verified", COUNT, "prompts")


def marker(role, stage):
    if role not in ROLES or stage not in ("draft", "answer"):
        raise ValueError("Unknown arithmetic exchange")
    return ROOT / f"{stage}-{role}.json"


def jobs():
    import rule_anchor_trial as t
    from campaign import Work

    yield Work(
        "balance-exchange-inputs",
        INPUTS,
        ("./torch-run", "rule_balance_exchange.py", "prepare"),
        (steps.fit.lessons.DONE,),
    )
    for stage in ("draft", "answer"):
        for role in ROLES:
            deps = [INPUTS, t.marker(role, "fresh")]
            if stage == "answer":
                deps.extend(marker(k, "draft") for k in ROLES)
            yield Work(
                f"balance-exchange-{stage}-{role}",
                marker(role, stage),
                (
                    *t.job(role, "fresh").command[:-3],
                    "rule_balance_exchange.py",
                    role,
                    stage,
                ),
                tuple(deps),
            )


def files(role):
    import rule_anchor_trial as t

    study, _ = t.family(role)
    return t.narrow.MODEL if role == "shield" else t.anchor.m.layer_trial.file_info(
        t.anchor.MODEL
    )[0], study.path(role)


def config(role, stage):
    import rule_anchor_trial as t

    marker(role, stage)
    plan = t.config(role, "fresh")
    cfg = {
        "version": 1,
        "role": role,
        "stage": stage,
        "model": plan["model"],
        "adapter": plan["adapter"],
        "engine": checksum(steps.m.layer_trial.runtime.SERVER),
        "cases": digest(cases()),
        "prompts": digest(ordered(read(INPUTS))),
        "budget": [live.reserve.CAP, live.reserve.END, live.reserve.LIMIT],
        "batch": live.BATCH,
    }
    if stage == "answer":
        cfg["sources"] = [read(marker(k, "draft"))["digest"] for k in ROLES]
    return cfg


def numeric(s):
    return str(s).strip() if re.fullmatch(r"-?[0-9]{1,12}", str(s).strip()) else ""


def lengths(streams):
    if set(streams) != set(ROLES) or any(len(v) != COUNT for v in streams.values()):
        raise ValueError("Incomplete work")
    return [
        min(len(w) for s in streams.values() for w in s[i : i + 4])
        for i in range(0, COUNT, 4)
    ]


def branches(prompts, work, limits, mode):
    if mode not in MODES or len(prompts) != len(work) or 4 * len(limits) != len(work):
        raise ValueError("Unmatched branches")
    rows = []
    for i, p in enumerate(prompts):
        source = work[i ^ ALTER.get(mode, 0)]
        size = len(source) if mode == "full" else limits[i // 4]
        if not 0 <= size <= len(source) <= live.reserve.CAP:
            raise ValueError("Unequal work allowance")
        rows.append(p + source[:size] + live.reserve.END)
    return rows


def validate(stage, data):
    if stage == "draft":
        if set(data) != {"work", "answers"} or len(data["work"]) != COUNT:
            raise ValueError("Missing work")
        for prefix in data["work"]:
            if not 0 <= len(prefix) <= live.reserve.CAP or any(
                type(v) is not int or not 0 <= v < 131072 or v in (2, 35)
                for v in prefix
            ):
                raise ValueError("Invalid draft")
        results = [data["answers"]]
    else:
        if set(data) != {
            "empty",
            *(f"{role}-{mode}" for role in ROLES for mode in MODES),
        }:
            raise ValueError("Missing reader")
        results = data.values()
    for values in results:
        if len(values) != COUNT or any(
            not isinstance(x, str) or x != numeric(x) for x in values
        ):
            raise ValueError("Malformed decisions")


def checked(role, stage, file=None):
    doc = read(file or marker(role, stage))
    data = doc["data"]
    if doc["config"] != config(role, stage) or doc["digest"] != digest(data):
        raise ValueError("Changed work or deployment")
    validate(stage, data)
    return data


def run(role, stage):
    cfg = config(role, stage)
    prompts = ordered(read(INPUTS))
    out = marker(role, stage)
    drafts = (
        {k: checked(k, "draft")["work"] for k in ROLES} if stage == "answer" else {}
    )
    with steps.server(*files(role), out.with_suffix(".log"), cfg) as engine:
        direct = live.pr.Portable(engine.client, live.BATCH, "direct")
        if stage == "draft":
            work, answers = replay.draft(engine, direct, prompts)
            data = {"work": work, "answers": list(map(numeric, answers))}
        else:
            limits = lengths(drafts)

            def evaluate(inputs, again=False):
                return list(map(numeric, replay.complete(direct, inputs, replay=again)))

            data = {"empty": evaluate([p + live.reserve.END for p in prompts], True)}
            for k, work in drafts.items():
                for mode in MODES:
                    data[f"{k}-{mode}"] = evaluate(
                        branches(prompts, work, limits, mode)
                    )
                    print("Completed", role, k, mode, flush=True)
    tmp = out.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(role, stage, tmp)
    tmp.replace(out)
    print("Verified", role, stage, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    else:
        run(*sys.argv[1:])
