"""Change wording and irrelevant context on the identical deployed model and routes."""

import argparse
import os
import random
import re
import resource
import time
from string import ascii_uppercase

from binding_portable import BINS, checksum
from depth_fit import FINAL
from evaluate_gguf import check_template
from inquiry import write
from mac_core import server
from memory_watch import GIB, available
from portable_reasoning import export_info
from relay_study import DIRECT, MODES, ROOT, panel, source
from skills_probe import LAB, digest
from width_study import SEEDS, read

NAME = source(SEEDS[0])
FMT = "Q4_K_M"
THREADS = 4
FOLDER = ROOT / NAME / "wording"
FORMATS = (FMT, "BF16")


def folder(fmt):
    if fmt not in FORMATS:
        raise ValueError("Unknown export")
    return FOLDER if fmt == FMT else FOLDER / fmt


def destination(fmt):
    return folder(fmt) / "complete.json"


BUDGET = MODES["direct"]
KINDS = ("new", "original")
STEPS = (4, 6)


def trials():
    from relay_depth import STUDY

    _, count, _ = STUDY[FINAL]
    groups = [[] for _ in range(count)]
    for q in panel(FINAL):
        i, step, j = map(int, q.uid.split("-")[-3:])
        if step in STEPS:
            groups[i].append((step, j, q))
    planned = []
    rng = random.Random(139017)
    for i, group in enumerate(groups):
        prefix = group[0][2].prefix
        edges = dict(re.findall(r"([A-Z]) -> ([A-Z])", prefix))
        last = sorted(set(edges.values()) - set(edges))
        unused = sorted(set(ascii_uppercase) - set(edges) - set(edges.values()))
        if len(last) != 3 or len(unused) != 5:
            raise ValueError("Unexpected last table")
        tail = dict(zip(rng.sample(last, 3), rng.sample(unused, 3), strict=True))
        extra = "\nStep 7: " + ", ".join(f"{a} -> {b}" for a, b in tail.items()) + "."
        for extend in rng.sample([False, True], 2):
            block = []
            for step, j, q in group:
                start = re.search(r"Begin on ([A-Z])\.", q.prompt)[1]
                route = [start]
                for _ in range(6):
                    route.append(edges[route[-1]])
                if q.prefix != prefix or route[step] != q.gold:
                    raise ValueError("Unexpected route")
                old = f"\nStart at {start}. Follow the first {step} steps in order. Give only the letter reached."
                for kind in KINDS:
                    question = old if kind == "original" else q.prompt[len(prefix) :]
                    prompt = prefix + (extra if extend else "") + question
                    block.append(
                        (
                            i,
                            step,
                            j,
                            extend,
                            kind,
                            prompt,
                            q.gold,
                            q.options,
                            "".join(tail.values()),
                        )
                    )
            rng.shuffle(block)
            planned.extend(block)
    if len({a[5] for a in planned}) != count * len(STEPS) * 3 * 4:
        raise ValueError("Repeated or missing prompt")
    return planned


def identity(items, fmt=FMT):
    return {
        "weights": export_info(NAME, fmt),
        "threads": THREADS,
        "panel": digest((DIRECT, BUDGET, items)),
        "version": 1,
    }


def validate(state, items, partial=False, *, fmt=FMT):
    rows = state["rows"]
    if (
        state["spec"] != identity(items, fmt)
        or len(rows) > len(items)
        or (not partial and len(items) != len(rows))
    ):
        raise ValueError("Incomplete wording test or changed model")
    for trial, r in zip(items[: len(rows)], rows, strict=True):
        if (
            digest(trial) != r["id"]
            or not 0 < r["tokens"] <= BUDGET
            or not isinstance(r["done"], bool)
            or not isinstance(r["answer"], str)
            or (not r["done"] and r["answer"])
            or not r["seconds"] > 0
        ):
            raise ValueError("Unmatched response")
    return rows


def run(fmt):
    run_cpu(fmt, trials(), folder(fmt))


def run_cpu(fmt, items, out):
    final_file = out / "complete.json"
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError(
            "Run with CUDA_VISIBLE_DEVICES='' to reserve the GPU for the teacher"
        )
    if final_file.exists():
        validate(read(final_file), items, fmt=fmt)
        return
    info = identity(items, fmt)
    weights = info["weights"]
    model = LAB / NAME / "portable" / (fmt + ".gguf")

    def verify():
        if (
            model.stat().st_size != weights["bytes"]
            or checksum(model) != weights["sha256"]
        ):
            raise ValueError("Mismatched CPU file")

    if available() < 30 * GIB:
        raise RuntimeError("Insufficient headroom for simultaneous CPU evaluation")
    verify()
    out.mkdir(parents=True, exist_ok=True)
    pending = out / "answers.partial"
    state = read(pending) if pending.exists() else {"spec": info, "rows": []}
    rows = validate(state, items, partial=True, fmt=fmt)
    with (
        (out / "cpu.log").open("a") as log,
        server(
            model,
            str(BINS / "llama-server"),
            slots=1,
            log=log,
            cpu_threads=THREADS,
            show_buffers=True,
        ) as client,
    ):
        check_template(client)
        for trial in items[len(rows) :]:
            if available() < 28 * GIB:
                raise RuntimeError("Stop CPU evaluation to protect teacher")
            start = time.monotonic()
            ((answer, tokens, done),) = client.generate([(DIRECT, trial[5])], BUDGET)
            rows.append(
                {
                    "id": digest(trial),
                    "answer": answer if done else "",
                    "tokens": tokens,
                    "done": done,
                    "seconds": time.monotonic() - start,
                }
            )
            if len(rows) % 6 == 0:
                write(pending, state)
                print(
                    "CPU routes",
                    len(rows),
                    len(items),
                    round(available() / GIB, 1),
                    "GiB free",
                    flush=True,
                )
    verify()
    validate(state, items, fmt=fmt)
    state["peak_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    write(final_file, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=FORMATS, default=FMT)
    run(parser.parse_args().format)
