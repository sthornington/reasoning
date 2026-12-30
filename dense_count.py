"""Native one-site swaps on order and number counterfactuals."""

import itertools
import subprocess
import sys
from pathlib import Path
from statistics import mean
from time import monotonic

import dense_atoms_trial as r
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

a, f = r.a, r.f
ROOT = a.ROOT / "count"
EXE = ROOT / "swap"
TRAIN = "original"
REPEAT = "changed"
BITS = tuple(itertools.product((0, 1), repeat=4))
TWOS = tuple(i for i, b in enumerate(BITS) if b.count(0) == 2)
ONES = tuple(i for i, b in enumerate(BITS) if b.count(0) == 1)


def marker(k):
    if k not in (TRAIN, REPEAT):
        raise ValueError(k)
    return ROOT / (k + ".json")


def trace(k):
    return marker(k).with_suffix(".bin")


def prompts(k):
    marker(k)
    if k == TRAIN:
        return [r.count_prompt(b) for b in BITS]
    return [
        "Sequence: "
        + ", ".join(a.LABELS[i] for i in b)
        + ". Count the YES entries. Write just the number in words."
        for b in BITS
    ]


def original():
    rows = read(r.marker(f.OUTCOME))["data"]["count"]
    if read(r.marker(f.OUTCOME))["digest"] != digest(read(r.marker(f.OUTCOME))["data"]):
        raise ValueError("Changed reference")
    # Recover the original order from the actual recorded YES and NO choices.
    cases = r.inputs()
    lookup = list(dict.fromkeys(p for t in cases for p in a.prompts(t)))
    judge = read(r.marker(f.OUTCOME))["data"]["judge"]
    if digest(lookup) != judge["prompts"]:
        raise ValueError("Judge mismatch")
    decisions = {
        p: int(s[1] > s[0]) for p, (_, _, s) in zip(lookup, judge["rows"], strict=True)
    }
    keys = list(
        dict.fromkeys(
            tuple(decisions[p] for p in a.prompts(t)[i : i + 4])
            for t in cases
            for i in range(0, 16, 4)
        )
    )
    if len(keys) != 16 or digest([r.count_prompt(b) for b in keys]) != rows["prompts"]:
        raise ValueError("Missing orders")
    full = [rows["rows"][keys.index(b)] for b in BITS]
    wrong = [
        i
        for i, (_, _, s) in enumerate(full)
        if max(range(5), key=lambda j: s[j + 2]) != BITS[i].count(0)
    ]
    if (
        len(wrong) != 3
        or not set(wrong) < set(TWOS)
        or any(full[i][1] != a.IDS[3] for i in wrong)
    ):
        raise ValueError("Unexpected counting errors")
    return full, wrong


def design(sites, wrong):
    for l in sites:
        yield 0, 0, l
        for i in wrong:
            for j in TWOS:
                if j not in wrong:
                    yield i, j, l
                    yield j, i, l
        for i in ONES:
            for j in TWOS:
                if sum(x != y for x, y in zip(BITS[i], BITS[j], strict=True)) == 1:
                    yield i, j, l
                    yield j, i, l


def metrics(rows, sites, wrong):
    def gap(row):
        return row[2][4] - row[2][3]

    scores = {str(l): {"order": [], "number": []} for l in sites}
    for (i, j, l), y in zip(design(sites, wrong), rows[16:], strict=True):
        delta = gap(y) - gap(rows[i])
        if i == j:
            if y != rows[i]:
                raise ValueError("Identity mismatch")
            continue
        if i in TWOS and j in TWOS:
            scores[str(l)]["order"].append(delta if i in wrong else -delta)
        else:
            scores[str(l)]["number"].append(delta if j in TWOS else -delta)
    return {l: {k: mean(z) for k, z in v.items()} for l, v in scores.items()}


def sources():
    return (*a.sources()[:2], Path("dense_count.cpp").read_text())


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, src in zip(
        ("network_head.h", "network_body.h", "swap.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(src)
    a.t.c.b.v.t.build(ROOT / "swap.cpp", EXE)


def config(k):
    if k == TRAIN:
        sites = list(range(26))
    else:
        sites = [checked(TRAIN)["leader"]]
    full, wrong = original()
    return {
        "version": 1,
        "sites": sites,
        "source": digest(sources()),
        "exe": checksum(EXE),
        "libs": a.config()["libs"],
        "model": a.config()["model"],
        "adapter": f.records()["files"][f.OUTCOME]["sha256"],
        "wrong": wrong,
        "base": digest(full),
        "input": digest((a.t.g.DIRECT, prompts(k), list(design(sites, wrong)))),
    }


def checked(k, file=None):
    doc = read(file or marker(k))
    data = doc["data"]
    cfg = config(k)
    rows = data["rows"]
    sites = cfg["sites"]
    scores = metrics(rows, sites, cfg["wrong"])
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or scores != data["scores"]
        or data["leader"] != max(sites, key=lambda l: scores[str(l)]["order"])
        or checksum(trace(k)) != data["trace"]
        or trace(k).stat().st_size != 16 * 26 * 8448 * 4
        or (k == TRAIN and rows[:16] != original()[0])
    ):
        raise ValueError("Invalid causal trace")
    return data


def run(k):
    if marker(k).exists():
        checked(k)
        return
    if k == TRAIN:
        r.checked(f.OUTCOME)
        build()
    cfg = config(k)
    model = a.t.model(a.t.BASE)
    if checksum(model) != cfg["model"]:
        raise ValueError("Wrong model")
    sites = cfg["sites"]
    tasks = list(design(sites, cfg["wrong"]))
    payload = f"16 {len(tasks)}\n".encode() + b"".join(
        a.t.c.b.v.request((a.t.g.DIRECT, x)) for x in prompts(k)
    )
    payload += "".join(f"{i} {j} {l}\n" for i, j, l in tasks).encode()
    print("Native swaps", k, len(tasks), flush=True)
    tmp = trace(k).with_suffix(".partial")
    start = monotonic()
    log = marker(k).with_suffix(".log")
    with log.open("wb") as err:
        raw = subprocess.check_output(
            [EXE, model, f.path(f.OUTCOME), tmp], input=payload, stderr=err
        )
    seconds = monotonic() - start
    rows = a.decode(raw, len(tasks) + 16)
    scores = metrics(rows, sites, cfg["wrong"])
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or cfg != config(k)
        or checksum(model) != cfg["model"]
    ):
        raise ValueError("Changed deployment")
    tmp.replace(trace(k))
    leader = max(sites, key=lambda l: scores[str(l)]["order"])
    data = {
        "rows": rows,
        "scores": scores,
        "leader": leader,
        "trace": checksum(trace(k)),
        "seconds": seconds,
    }
    dest = marker(k).with_suffix(".pending")
    write(dest, {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, dest)
    dest.replace(marker(k))
    print(k, leader, scores[str(leader)], flush=True)


def jobs():
    from campaign import Work

    prev = r.marker(r.RESET)
    for k in (TRAIN, REPEAT):
        yield Work(
            "count-swap-" + k,
            marker(k),
            (*a.d.job().command[:-2], "dense_count.py", k),
            (prev, f.DONE),
        )
        prev = marker(k)


if __name__ == "__main__":
    run(sys.argv[1])
