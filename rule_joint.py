"""Score each proposed depth edit with all previously chosen bypasses active."""

import math
import subprocess
import time
from pathlib import Path
from statistics import mean

import rule_gaps_transfer as wide
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

g = wide.g
f = wide.f
ROOT = wide.ROOT / "joint"
EXE = ROOT / "traverse"
DONE = ROOT / "scan.json"
BLOCKS = tuple(range(6, 25))
STEPS = 8
PARTS = ("select", "check")


def job():
    from campaign import Work

    return Work(
        "rule-joint", DONE, (*g.job().command[:-1], "rule_joint.py"), (wide.DONE,)
    )


def sources():
    head, body, _ = wide.sources()
    return head, body, Path("rule_joint.cpp").read_text()


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, src in zip(
        ("network_head.h", "network_body.h", "joint.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(src)
    g.t.r.test.t.build(ROOT / "joint.cpp", EXE)


def config():
    ref, rows, path = wide.config()
    wide.checked()
    groups = [[r for r in rows if r[1] == part] for part in PARTS]
    if [len(x) for x in groups] != [22, 22]:
        raise ValueError("Unexpected splits")
    return (
        {
            "version": 1,
            "source": ref["model"],
            "prompts": digest(groups),
            "scan": digest(sources()),
            "steps": STEPS,
            "precision": sorted(f.WIDE),
        },
        groups,
        path,
    )


def mask(layout):
    if (
        not 1 <= len(layout) <= STEPS
        or not set(layout) <= set(BLOCKS)
        or len(set(layout)) != len(layout)
    ):
        raise ValueError("Invalid layout")
    return sum(1 << i for i in layout)


def prefix(groups):
    seqs = [s[: len(s) - n + 1] for rows in groups for _, _, s, _, n in rows]
    return (
        str(len(seqs))
        + "\n"
        + "".join(" ".join(map(str, (len(s), *s))) + "\n" for s in seqs)
    )


def observation(line, label):
    tag, token, value = line.split()
    token = int(token)
    value = float(value)
    if (
        tag != label
        or not 0 <= token < 131072
        or not 0 <= value < math.inf
        or (label == "source" and value != 0)
    ):
        raise ValueError("Invalid decision")
    return [token, value]


def decode(fp, groups, requests, *, encode=mask):
    send, receive = fp.stdin, fp.stdout
    send.write(prefix(groups))
    send.flush()
    source = [
        [observation(receive.readline(), "source")[0] for _ in part] for part in groups
    ]
    if receive.readline().strip() != "READY":
        raise ValueError("Missing self check")

    def evaluate(split, layout):
        count = len(groups[split])
        first = sum(map(len, groups[:split]))
        key = encode(layout)
        req = f"{first} {count} {key}"
        print(req, file=send, flush=True)
        results = [observation(receive.readline(), str(key)) for _ in range(count)]
        if receive.readline().strip() != "DONE " + req:
            raise ValueError("Incomplete combination")
        return results

    output = requests(evaluate, source)
    print("0 0 0", file=send, flush=True)
    send.close()
    if receive.readline().strip() != "RESTORED" or receive.read() or fp.wait():
        raise ValueError("Restore failed")
    return output


def interact(
    path, groups, requests, device="gpu", *, logs=ROOT, executable=EXE, encode=mask
):
    with (
        (logs / f"{device}.log").open("wb") as log,
        subprocess.Popen(
            [str(executable), str(path), device],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        ) as proc,
    ):
        try:
            return decode(proc, groups, requests, encode=encode)
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise


def cost(rows, results):
    by_kind = {kind: [] for kind in f.base.KINDS}
    for (k, *_), (token, kl) in zip(rows, results, strict=True):
        if type(token) is not int or not 0 <= token < 131072 or not 0 <= kl < math.inf:
            raise ValueError("Bad measurement")
        by_kind[k].append(-math.expm1(-kl))
    return mean(mean(v) for v in by_kind.values())


def search(rows, query):
    joint = []
    frozen = []
    history = []
    for step in range(STEPS):
        options = {
            i: cost(rows, query(0, (*joint, i))) for i in BLOCKS if i not in joint
        }
        if not step:
            original = options
        order = sorted(options, key=lambda i: (options[i], i))
        chosen = order[0]
        control = min(
            (
                x
                for x in original
                if x not in frozen and (x in f.WIDE) == (chosen in f.WIDE)
            ),
            key=lambda i: (original[i], i),
        )
        joint.append(chosen)
        frozen.append(control)
        history.append(
            {
                "joint": chosen,
                "frozen": control,
                "rank": order.index(control) + 1 if control in order else None,
            }
        )
    return history


def paths(history):
    return {k: [row[k] for row in history] for k in ("joint", "frozen")}


def experiment(groups, source, measure):
    cache = [{}, {}]

    def query(part, layout):
        key = str(mask(layout))
        if key not in cache[part]:
            cache[part][key] = measure(part, layout)
        return cache[part][key]

    history = search(groups[0], query)
    for part in range(2):
        for layout in paths(history).values():
            for n in range(1, STEPS + 1):
                cost(groups[part], query(part, layout[:n]))
    return {"source": source, "history": history, "records": cache}


def validate(groups, trial):
    for prompts, tokens in zip(groups, trial["source"], strict=True):
        if len(prompts) != len(tokens) or any(
            type(x) is not int or not 0 <= x < 131072 for x in tokens
        ):
            raise ValueError("Invalid references")
    expected = experiment(
        groups,
        trial["source"],
        lambda part, layout: trial["records"][part][str(mask(layout))],
    )
    if expected != trial:
        raise ValueError("Invalid selection replay")


def checked():
    cfg, groups, _ = config()
    doc = read(DONE)
    data = doc["data"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < math.inf
    ):
        raise ValueError("Changed traversal")
    validate(groups, data["trial"])
    return data["trial"]


def run():
    cfg, groups, path = config()
    if checksum(path) != cfg["source"]:
        raise ValueError("Changed wider source")
    build()
    start = time.monotonic()
    trial = interact(
        path, groups, lambda measure, source: experiment(groups, source, measure)
    )
    data = {"seconds": time.monotonic() - start, "trial": trial}
    validate(groups, trial)
    if cfg != config()[0] or checksum(path) != cfg["source"]:
        raise ValueError("Changed experiment")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print("Verified", paths(trial["history"]), round(data["seconds"], 1))


if __name__ == "__main__":
    run()
