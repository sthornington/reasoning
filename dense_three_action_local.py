"""CPU-only nine-action inference. This file travels with the local weights."""

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
ACTIONS = ("YES", "NO", "UNKNOWN", "X", "Y", "A", "B", "LOOKUP A", "LOOKUP B")
ROW = struct.Struct("<9d")


def encode(request):
    system, user = request["system"], request["user"]
    if not isinstance(system, str) or not isinstance(user, str):
        raise TypeError("Expected strings for system and user")
    prompt = f"<s>[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][INST]{user}[/INST][THINK][/THINK]Response:"
    data = prompt.encode()
    if len(data) > 8192 or 0 in data:
        raise ValueError("Invalid input length or null byte")
    return data


def decide(scores):
    if (
        len(scores) != 9
        or not all(map(math.isfinite, scores))
        or scores.count(max(scores)) != 1
    ):
        raise ValueError("Invalid action scores")
    return {"action": ACTIONS[scores.index(max(scores))], "scores": scores}


def infer(requests):
    rows = [encode(request) for request in requests]
    if not 1 <= len(rows) <= 1440:
        raise ValueError("Supply 1 to 1,440 JSON lines")
    payload = (
        str(len(rows))
        + "\n"
        + "".join(" ".join(map(str, [len(row), *row])) + "\n" for row in rows)
    )
    env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT), CUDA_VISIBLE_DEVICES="")
    with TemporaryDirectory() as scratch:
        dest = Path(scratch) / "result.bin"
        proc = subprocess.run(
            [
                ROOT / "inference",
                ROOT / "body.gguf",
                ROOT / "adapter.gguf",
                dest,
                "3",
                ROOT / "action.head",
            ],
            check=False,
            input=payload,
            env=env,
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            errors="replace",
        )
        if proc.returncode:
            raise RuntimeError(
                "CPU inference failed. Check the local libraries and the 487-token input limit. "
                + proc.stderr[-300:]
            )
        raw = dest.read_bytes()
        if len(raw) != len(rows) * ROW.size + 16:
            raise ValueError("Incomplete response")
        return [decide(scores) for scores in ROW.iter_unpack(raw[:-16])]


if __name__ == "__main__":
    for record in infer([json.loads(line) for line in sys.stdin if line.strip()]):
        print(json.dumps(record))
