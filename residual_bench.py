"""Same-work CPU timing and peak resident memory for the repacked models."""

import fcntl
import math
import os
import time
from pathlib import Path

import bit_cpu as cpu
import ffn_residual as r
from binding_portable import BINS, checksum
from inquiry import write
from mac_core import server
from skills_probe import digest
from width_study import read

DEST = r.ROOT / "cpu-runtime.json"
ORDER = list(cpu.CORRECTIONS)
SEQUENCE = ORDER + ORDER[::-1]
LIMIT = 16
PROMPT = (
    "Continue the sequence in plain text.",
    "List the first twelve positive multiples of three in order, separated by spaces.",
)


def spec():
    return setup({k: cpu.plan(k, "fresh")["model"]["sha256"] for k in ORDER})


def setup(files):
    keys = list(files)
    if not keys or len(set(files.values())) != len(keys):
        raise ValueError("Missing or duplicate benchmark inputs")
    return {
        "files": files,
        "server": checksum(BINS / "llama-server"),
        "threads": 3,
        "sequence": keys + keys[::-1],
        "prompt": digest(PROMPT),
        "output": LIMIT,
        "version": 1,
    }


def peak(pid):
    lines = Path("/proc", str(pid), "status").read_text().splitlines()
    (line,) = (s for s in lines if s.startswith("VmHWM:"))
    _, number, unit = line.split()
    if unit != "kB":
        raise ValueError("Unknown peak RSS unit")
    return int(number) / 1024


def checked(data, meta, partial=False):
    rows = data["rows"]
    sequence = meta["sequence"]
    if (
        data["spec"] != meta
        or data["digest"] != digest(rows)
        or len(rows) > len(sequence)
        or (not partial and len(rows) != len(sequence))
    ):
        raise ValueError("Unverified runtime")
    for k, row in zip(sequence, rows):
        if (
            row["file"] != k
            or row["input"] != rows[0]["input"]
            or row["count"] != rows[0]["count"]
            or row["generated"] != LIMIT
            or any(
                not math.isfinite(row[j]) or row[j] <= 0
                for j in ("seconds", "peak", "count")
            )
        ):
            raise ValueError("Unmatched workload")
    return rows


def run_suite(info, destination, resolve):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Requires CPU only")
    tmp = destination.with_suffix(".partial")
    rows = checked(read(tmp), info, True) if tmp.exists() else []
    sequence = info["sequence"]
    for i in range(len(rows), len(sequence)):
        k = sequence[i]
        model = resolve(k)
        if checksum(model) != info["files"][k]:
            raise ValueError("Changed model")
        with (
            (destination.parent / f"cpu-{i}.log").open("w") as log,
            server(
                model,
                str(BINS / "llama-server"),
                slots=1,
                log=log,
                cpu_threads=info["threads"],
            ) as client,
        ):
            cpu.d.pr.check_template(client)
            tokens = client.tokens(*PROMPT)

            def generate(ids, n, client=client):
                return client.request(
                    "/completion",
                    {
                        "prompt": ids,
                        "n_predict": n,
                        "temperature": 0,
                        "ignore_eos": True,
                        "return_tokens": True,
                        "cache_prompt": False,
                        "seed": 133,
                    },
                )

            generate([1, 17, 34, 35], 1)
            start = time.monotonic()
            result = generate(tokens, LIMIT)
            elapsed = time.monotonic() - start
            if result["timings"]["prompt_n"] != len(tokens):
                raise ValueError("Prompt cache mismatch")
            rows.append(
                {
                    "file": k,
                    "seconds": elapsed,
                    "count": len(tokens),
                    "generated": len(result["tokens"]),
                    "input": digest(tokens),
                    "peak": peak(client.pid),
                }
            )
        data = {"digest": digest(rows), "spec": info, "rows": rows}
        checked(data, info, True)
        write(tmp, data)
        print("Verified", k, round(elapsed, 2), rows[-1]["peak"], flush=True)
    checked(read(tmp), info)
    tmp.replace(destination)


def run():
    run_suite(spec(), DEST, cpu.model)


if __name__ == "__main__":
    with (r.ROOT / "bench.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not DEST.is_file():
            run()
        checked(read(DEST), spec())
