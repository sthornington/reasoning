"""Check free answers in single-user CPU and GPU runtimes on four map families."""

import argparse
import fcntl
import os

import block_trial as t
from inquiry import write
from skills_probe import digest
from width_study import read

e = t.e
DEST = t.b.BASE / "cpu-answers"
INDICES = tuple(i * 18 + j for i in range(0, t.r.N, 4) for j in range(6))


def marker(k, gpu=False):
    return DEST / (k + ("-gpu" if gpu else "") + ".json")


def questions():
    items = t.r.items()
    return [items[i] for i in INDICES]


def setup(k, gpu=False):
    return {
        "model": e.rev.fingerprint(k),
        "inputs": digest((t.r.m.v.r.DIRECT, questions())),
        "server": e.checksum(e.BINS / "llama-server"),
        "threads": None if gpu else 3,
        "budget": 24,
    }


def checked(k, gpu=False):
    rec = read(marker(k, gpu))
    results = rec["rows"]
    if rec["spec"] != setup(k, gpu) or rec["digest"] != digest(results):
        raise ValueError("Changed runtime panel")
    right = []
    for q, resp in zip(questions(), results, strict=True):
        if (
            resp["uid"] != q.uid
            or not 0 < resp["tokens"] <= 24
            or type(resp["done"]) is not bool
        ):
            raise ValueError("Inconsistent CPU output")
        right.append(resp["done"] and resp["text"] == q.gold)
    return (
        sum(right),
        {i // 6 for i in range(0, len(right), 6) if all(right[i : i + 6])},
        sum(not x["done"] for x in results),
    )


def run(k, gpu=False):
    cfg = setup(k, gpu)
    file = e.rev.student_file(k)
    if e.checksum(file) != cfg["model"]:
        raise ValueError("Invalid runtime file")
    with (
        marker(k, gpu).with_suffix(".log").open("w") as log,
        e.server(
            file,
            str(e.BINS / "llama-server"),
            slots=1,
            log=log,
            cpu_threads=cfg["threads"],
        ) as client,
    ):
        e.pr.check_template(client)
        model = e.Student(client, "direct")
        model.engine.slots = 1
        rows = []
        for q in questions():
            [(text, n, done)] = model.generate([(t.r.m.v.r.DIRECT, q.prompt)], 24)
            rows.append(
                {"uid": q.uid, "tokens": n, "done": done, "text": text if done else ""}
            )
            if len(rows) % 6 == 0:
                print("Map answers", k, len(rows), flush=True)
    if e.checksum(file) != cfg["model"]:
        raise ValueError("Changed runtime source")
    write(marker(k, gpu), {"spec": cfg, "rows": rows, "digest": digest(rows)})
    checked(k, gpu)


def gpu_job():
    from campaign import Work

    return Work(
        "cut-single-gpu",
        marker(next(reversed(t.FILES)), True),
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "block_cpu.py",
            "--gpu",
        ),
        (t.b.DONE, *(t.r.marker(k, "direct") for k in t.FILES)),
    )


def job():
    from campaign import Work

    return Work(
        "cut-cpu-check",
        marker(next(reversed(t.FILES))),
        ("env", "CUDA_VISIBLE_DEVICES=", "python3", "-u", "block_cpu.py"),
        (t.BENCH,),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    gpu = parser.parse_args().gpu
    if not gpu and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Requires CPU")
    DEST.mkdir(exist_ok=True, parents=True)
    with (DEST / ("gpu.lock" if gpu else "run.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for k in t.FILES:
            if not marker(k, gpu).exists():
                run(k, gpu)
            checked(k, gpu)
