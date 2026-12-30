"""Matched native features for transferring two operations between student widths."""

import subprocess
from pathlib import Path
from time import monotonic

import dense_count_trial as count
import dense_five as wide
import dense_narrow_trial as small
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

n = small.n
a = n.a
ROOT = n.ROOT / "bridge"
TRACE = ROOT / "response.bin"
DONE = ROOT / "observed.json"
STRIDE = n.HIDDEN + 3072


def prompts():
    return a.train()[1] + count.c.prompts(count.c.TRAIN)


def teacher():
    """Use only the wider model's discovery responses, never the test answers."""
    data, _ = wide.checked()
    js = wide.design(wide.training())
    all_rows = wide.unpack(js, data["judge"])
    votes = [int(s[1] > s[0]) for _, _, s in all_rows]
    cs = [wide.r.count_prompt(votes[i : i + 4]) for i in range(0, len(js), 4)]
    by_prompt = dict(zip(js, all_rows, strict=True))
    by_prompt.update(zip(cs, wide.unpack(cs, data["count"]), strict=True))
    inputs = prompts()
    if len(set(inputs)) != 331 or len(set(cs)) != 16:
        raise ValueError("Missing training prompts")
    bonus = wide.config()["bonus"]
    rows = [by_prompt[p][2] for p in inputs]
    return [s[0] - s[1] for s in rows[:315]], [
        [s[2], s[3], s[4] + bonus, s[5], s[6]] for s in rows[315:]
    ]


def config():
    return {
        "source": checksum(Path(__file__)),
        "probe": n.config(),
        "truth": small.fit.records()["files"][small.OUTCOME]["sha256"],
        "inputs": digest(prompts()),
        "targets": digest(teacher()),
        "guard": read(n.OBSERVED)["digest"],
    }


def checked(file=DONE):
    doc = read(file)
    data = doc["data"]
    small.fit.checked()
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or len(data["rows"]) != 331
        or data["rows"][315:] != read(small.fit.BIAS)["data"]["rows"]
        or not data["seconds"] > 0
        or TRACE.stat().st_size != 331 * STRIDE * 4
        or data["trace"] != checksum(TRACE)
    ):
        raise ValueError("Invalid narrow model measurement")
    return data


def run():
    if DONE.exists():
        checked()
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    n.checked()
    if checksum(n.MODEL) != cfg["probe"]["model"]:
        raise ValueError("Changed student")
    ps = prompts()
    payload = f"{len(ps)} 1\n".encode() + b"".join(
        a.t.c.b.v.request((a.t.g.DIRECT, s)) for s in ps
    )
    tmp = TRACE.with_suffix(".partial")
    log = ROOT / "observe.log"
    start = monotonic()
    with log.open("wb") as stream:
        raw = subprocess.check_output(
            [n.EXE, n.MODEL, small.adapter(small.OUTCOME), tmp, "gpu"],
            input=payload,
            stderr=stream,
            env=n.environment(),
        )
    data = {
        "seconds": monotonic() - start,
        "rows": a.decode(raw, len(ps)),
        "trace": checksum(tmp),
    }
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or cfg != config()
        or checksum(n.MODEL) != cfg["probe"]["model"]
    ):
        raise ValueError("Changed or incomplete deployment")
    tmp.replace(TRACE)
    temp = DONE.with_suffix(".pending")
    write(temp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(temp)
    temp.replace(DONE)
    print("Confirmed native adapter and 16 original count responses", flush=True)


def job():
    from campaign import Work

    return Work(
        "bridge-capture",
        DONE,
        (*n.job().command[:-1], "dense_bridge.py"),
        (small.marker(small.RESET), wide.OBSERVED),
    )


if __name__ == "__main__":
    run()
