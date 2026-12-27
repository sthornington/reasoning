"""Re-evaluate every question with a longer deadline and measure run-to-run changes."""

import argparse
import time
from contextlib import contextmanager

import portable_reasoning as pr
from binding_portable import BINS, checksum
from cognition import DIRECT
from drift_fit import SOURCE
from extended_study import configure
from inquiry import write
from mac_core import server
from matched_width import FMT
from reasoning_guard import (
    ANCESTORS,
    BATCH,
    ROOT,
    expected_id,
    original_id,
    questions,
    validate,
)
from retention_limits import MODE, breakdown
from skills_probe import LAB, digest
from teacher_report import paired_questions
from width_study import read

LIMIT = 2048
CAPS = (768, 1024, 1536, LIMIT)
STUDY = ROOT / "deadlines"
ROLES = {
    "teacher": "120B",
    "core": ANCESTORS["core"],
    "wide": ANCESTORS["wide"],
    "student": ANCESTORS["student"],
    "small": "Mixed 1.96B Q4",
}


def done(role):
    return STUDY / (role + ".json")


def previous(role):
    if role == "small":
        return pr.destination(SOURCE, FMT, False) / (MODE + "-complete.json")
    return ROOT / role / "complete.json"


def baseline(role):
    if not previous(role).exists():
        raise ValueError("Previous run incomplete")
    if role == "small":
        data, info = pr.checked(SOURCE, FMT, MODE)
        fp = info["spec"]["weights"]["sha256"]
    else:
        data = read(ROOT / role / (MODE + ".json"))
        fp = expected_id(role)
        if read(previous(role)) != {"model": fp, "guard": digest(questions())}:
            raise ValueError("Wrong initial model")
    _, wins, groups = validate(data, fp, MODE)
    return data, fp, {i for i, v in wins.items() if v}, groups


def spec(role):
    data, fp, _, _ = baseline(role)
    return {
        "role": role,
        "fp": fp,
        "baseline": digest(data),
        "limit": LIMIT,
        "batch": 24 if role == "teacher" else BATCH,
        "inputs": pr.PINNED,
        "cases": digest(questions()),
        "version": 1,
    }


@contextmanager
def run_engine(role, fp):
    if role == "teacher":
        from teach_large import LargeTeacher

        engine = LargeTeacher(context=3072, memory_fraction=0.695)
        engine.thinking = True
        yield engine.generate
    elif role == "small":
        path = LAB / SOURCE / "portable" / (FMT + ".gguf")
        if checksum(path) != fp:
            raise ValueError("Wrong deployed model")
        with (
            done(role).with_suffix(".log").open("w") as log,
            server(
                path,
                str(BINS / "llama-server"),
                slots=BATCH,
                context_per_slot=2560,
                log=log,
            ) as client,
        ):
            pr.check_template(client)
            engine = pr.Portable(client, BATCH, MODE)

            def generate(inputs, budget):
                ids = [engine.ids[p] for p in inputs]
                if any(len(seq) + budget >= 2560 for seq in ids):
                    raise ValueError("Context too long")
                results = engine.complete(ids, budget)
                return [engine.decode(r, budget) for r in results]

            yield generate
        if checksum(path) != fp:
            raise ValueError("Changed deployed model")
    else:
        from skills_probe import load_engine

        engine = load_engine(role)
        if original_id(engine, role) != fp:
            raise ValueError("Wrong native model")
        pr.verified_inputs(engine.tok)
        configure(engine)
        yield engine.generate
        if original_id(engine, role) != fp:
            raise ValueError("Changed native model")


def check(data, plan, partial=False):
    rows = data["rows"]
    qs = questions()
    if (
        data["plan"] != plan
        or data["checksum"] != digest((plan, rows))
        or len(rows) > len(qs)
        or (not partial and len(rows) != len(qs))
    ):
        raise ValueError("Changed extension")
    for q, r in zip(qs[: len(rows)], rows, strict=True):
        if (
            set(r) != {"uid", "done", "correct", "tokens"}
            or q.uid != r["uid"]
            or type(r["done"]) is not bool
            or type(r["correct"]) is not bool
            or type(r["tokens"]) is not int
            or not 1 <= r["tokens"] <= LIMIT
            or (not r["done"] and (r["correct"] or r["tokens"] != LIMIT))
        ):
            raise ValueError("Bad timing record")
    return rows


def collect(plan, pending, generate):
    qs = questions()
    n = plan["batch"]
    data = (
        read(pending)
        if pending.exists()
        else {"plan": plan, "rows": [], "checksum": digest((plan, []))}
    )
    rows = check(data, plan, partial=True)
    if len(rows) < len(qs) and len(rows) % n:
        raise ValueError("Incomplete batch")
    for i in range(len(rows), len(qs), n):
        batch = qs[i : i + n]
        start = time.monotonic()
        result = generate([(DIRECT, q.prompt) for q in batch], LIMIT)
        for q, (pred, length, finished) in zip(batch, result, strict=True):
            # Native and GGUF exclude the terminating EOS. vLLM reports sampled IDs.
            tokens = length + int(finished and plan["role"] != "teacher")
            rows.append(
                {
                    "uid": q.uid,
                    "done": finished,
                    "tokens": tokens,
                    "correct": finished
                    and pred.strip().casefold() == q.answer.casefold(),
                }
            )
        data["checksum"] = digest((plan, rows))
        check(data, plan, partial=True)
        write(pending, data)
        print(
            plan["role"], len(rows), round(time.monotonic() - start, 1), "s", flush=True
        )
    check(data, plan)
    return data


def run(role):
    plan = spec(role)
    path = done(role)
    path.parent.mkdir(parents=True, exist_ok=True)
    with run_engine(role, plan["fp"]) as generate:
        data = collect(plan, path.with_suffix(".partial"), generate)
    check(data, spec(role))
    write(path, data)


def jobs():
    from campaign import Work

    for role in ROLES:
        cmd = ("./torch-run",)
        if role == "teacher":
            cmd = ("./vllm-run", "memory_watch.py")
        elif role == "small":
            cmd = ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
        yield Work(
            "deadline-" + role,
            done(role),
            (*cmd, "deadline_extension.py", role),
            (previous(role),)
            if role == "teacher"
            else (previous(role), done("teacher")),
        )


def at(rows, cap):
    scores = {r["uid"]: r["tokens"] <= cap and r["correct"] for r in rows}
    hits, _ = paired_questions(questions(), scores)
    return {k for k, v in hits.items() if v}


def report():
    from followups import row
    from reasoning_guard_report import TITLES

    if not done("teacher").exists():
        return []
    table = []
    capabilities = []
    original_teacher = baseline("teacher")[2]
    for role, title in ROLES.items():
        if not done(role).exists():
            continue
        prev, _, initial, groups = baseline(role)
        rows = check(read(done(role)), spec(role))
        series = [at(rows, cap) for cap in CAPS]
        end = series[-1]
        if role == "teacher":
            target = end
            lost = recovered = "–"
        else:
            _, loss = breakdown(prev["rows"], original_teacher)
            lost = len(loss["time"])
            recovered = len(loss["time"] & end)
        table.append(
            row(
                title,
                len(initial),
                *(len(s) for s in series),
                len(initial - series[0]),
                len(series[0] - initial),
                len(end - series[0]),
                sum(not r["done"] for r in rows),
                lost,
                recovered,
                len(target - end),
            )
        )
        for k, keys in groups.items():
            ids = set(keys)
            capabilities.append(
                row(
                    title,
                    TITLES[k],
                    len(ids & initial),
                    len(ids & end),
                    len(ids & initial - end),
                    len(ids & end - initial),
                    len(ids & target - end),
                )
            )
    return [
        "### How many misses does a longer deadline recover?",
        "",
        "We [rerun all 224 questions](ACTIVATIONS.md#would-more-time-recover-the-missing-teacher-successes) with up to 2,048 tokens per reply. Original is the previous 768-token run. The four deadlines use the same new generations. Lost and Gained compare the two 768 scores by pair. Later counts pairs that needed more than 768 tokens within the new run. Cut counts individual timeouts at 2,048. Time counts original teacher successes lost only to student timeouts. Recovered counts how many of those pairs the new run solved. Missing compares against the teacher at 2,048. Tokenizers differ and the questions have been seen before. Games and tools are excluded.",
        "",
        "| Model | Original | 768 | 1,024 | 1,536 | 2,048 | Lost | Gained | Later | Cut | Time | Recovered | Missing |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "The following changes compare the earlier 768-token run and the new 2,048-token run. Each skill has 16 pairs.",
        "",
        "| Model | Skill | Original | 2,048 | Lost | Gained | Missing |",
        "|---|---|---:|---:|---:|---:|---:|",
        *capabilities,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    run(parser.parse_args().role)
