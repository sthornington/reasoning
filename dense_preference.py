"""Distill a quartet's shared preference into an independent rank-one edit."""

import math
import random
import subprocess
import sys
from pathlib import Path
from time import monotonic

import dense_cross_trial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, net, m = t.cases, t.net, t.study
ROOT = c.ROOT / "preference"
DONE = ROOT / "fit.json"
SEED = 373301
RIDGE = 0.01
PLAIN, PATCH = SOURCES = (t.SMALL, t.fit.TRANSFER)
SOLO, BOTH, MIX = ARMS = ("solo", "both", "shuffle")
ORDER = (*SOURCES, *ARMS, t.RESET)
FIT, SAME, A, B = SPLITS = ("calibration", "familiar", "first", "second")
N = 128
D = 3072


def fresh(rng, split, domain, num):
    if split not in (A, B):
        raise ValueError("Unknown replication")
    version = int(split == B)
    first, second, one, two = rng.sample(c.NAMES, 4)
    limit = rng.randint(24, 76)
    start = limit + rng.randint(11, 22)
    amounts = [limit - rng.randint(1, 7), limit + rng.randint(1, 7)]
    rows = []
    flip = rng.randrange(4)
    for j in range(4):
        u, v = (j ^ flip) % 2, (j ^ flip) // 2
        x, y = (first, second)[u], (first, second)[v]
        dest = (one, two)[v]
        a, b = amounts[u], amounts[1 - u]
        comp = ("more", "fewer")[v]
        if domain == "balance":
            text = (
                f"A jar contained {start} beads. After {start - a} were removed, were there {comp} than {limit} beads in it?",
                f"Of {start} tickets, the box office sold {start - a}. Are there {comp} than {limit} unsold tickets?",
            )[version]
            yes = (a > limit) != bool(v)
        elif domain == "logic":
            text = (
                f"Each clerk serves one office. {first} serves {one}. {second} serves {two}. Does {x} serve {dest}?",
                f"Two buses have different destinations. {first} goes to {one} and {second} goes to {two}. Will bus {x} arrive at {dest}?",
            )[version]
            yes = u == v
        elif domain == "evidence":
            text = (
                f"The qualifying score is {limit} or higher. {first} scored {a} and {second} scored {b}. Does {y} qualify?",
                f"The weights in grams are {first} {a}, {second} {b}. Does {y} weigh at least {limit} grams?",
            )[version]
            yes = (a, b)[v] >= limit
        elif domain == "lookup":
            text = (
                f"Your assignment requires only the complete map of {y}. You already possess the entire map of {x} and no other map. Do you need to obtain a map?",
                f"The full data for {x} alone are available. You are required to check only the data for {y}. Is it necessary to retrieve more data?",
            )[version]
            yes = x != y
        else:
            raise ValueError("Unknown domain")
        rows.append(c.Item(domain, f"Task {num}. " + text, yes))
    return rows


def panels(excluded):
    rng = random.Random(SEED)
    identifiers = iter(rng.sample(range(1000, 10000), 128))
    seen = {q.prompt.split(". ", 1)[1] for q in excluded}
    result = {}
    for split in SPLITS:
        batch = []
        for j in range(8):
            for d in c.DOMAINS:
                num = next(identifiers)
                for _ in range(100):
                    if split in (FIT, SAME):
                        group = c.group(d, (c.FIT, c.CHECK)[j % 2], rng, num)
                    else:
                        group = fresh(rng, split, d, num)
                    keys = {q.prompt.split(". ", 1)[1] for q in group}
                    if len(keys) == 4 and not keys & seen:
                        break
                else:
                    raise ValueError("Prompt collision")
                seen.update(keys)
                a, b, z, w = [q.yes for q in group]
                if a != w or b != z or a == b:
                    raise ValueError("Unbalanced calibration")
                batch.extend(group)
        if len(batch) != N:
            raise ValueError("Incomplete panel")
        result[split] = batch
    return result


def items():
    return panels(t.items())


def marker(k):
    if k not in ORDER:
        raise ValueError("Unknown file")
    return ROOT / (k + ".json")


def capture_file(k):
    if k not in SOURCES:
        raise ValueError("Unknown parent")
    return ROOT / ("train-" + k + ".json")


def trace(k):
    return capture_file(k).with_suffix(".bin")


def path(k):
    if k not in ARMS:
        raise ValueError("Unknown edit")
    return ROOT / (k + ".gguf")


def setup(k):
    data = items()
    return {
        "source": checksum(Path(__file__)),
        "base": t.config(k),
        "guard": digest(net.n.history()),
        "prompts": {
            key: digest([q.prompt for q in rows]) for key, rows in data.items()
        },
    }


def captured(k, file=None):
    data = m.load(file or capture_file(k), setup(k))
    if (
        len(data["rows"]) != N + 512
        or checksum(trace(k)) != data["sha256"]
        or trace(k).stat().st_size != (N + 512) * D * 8
        or not 0 < data["seconds"] < 1e6
    ):
        raise ValueError("Invalid capture")
    return data


def execute(rows, adapter, keep, stem):
    model = net.n.MODEL
    before = read(c.SEAL)[t.SMALL]
    if checksum(model) != before:
        raise ValueError("Base changed")
    data = net.payload(rows, [])
    header, body = data.split(b"\n", 1)
    if header != f"{len(rows)} 0".encode():
        raise ValueError("Incorrect probe header")
    inp = f"{len(rows)} {int(keep)}\n".encode() + body
    tmp = stem.with_suffix(".partial")
    log = stem.with_suffix(".log")
    start = monotonic()
    with log.open("wb") as stream:
        raw = subprocess.check_output(
            [net.n.EXE, model, adapter or "none", tmp, "gpu"],
            env=net.n.environment(),
            input=inp,
            stderr=stream,
        )
    out = {"rows": net.a.decode(raw, len(rows)), "seconds": monotonic() - start}
    if (
        tmp.stat().st_size != int(keep) * len(rows) * D * 8
        or b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or checksum(model) != before
    ):
        raise ValueError("Probe failed")
    if keep:
        out["sha256"] = checksum(tmp)
        tmp.replace(stem.with_suffix(".bin"))
    else:
        tmp.unlink()
    return out


def capture(k):
    dest = capture_file(k)
    if dest.exists():
        captured(k)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = setup(k)
    guards = net.n.history()
    rows = items()[FIT] + guards
    data = execute(rows, t.adapter(k), True, dest)
    if [row[0] for row in data["rows"][N:]] != list(map(len, guards)):
        raise ValueError("Different tool histories")
    m.save(dest, cfg, data, lambda f: captured(k, f))
    print("Verified", k, N, "calibration rows", len(guards), "guards", flush=True)


def config():
    return {
        "source": checksum(Path(__file__)),
        "parents": {k: read(capture_file(k))["digest"] for k in SOURCES},
        "ridge": RIDGE,
        "seed": SEED,
    }


def direction(gg):
    import numpy as np

    tables = {tensor.name: tensor for tensor in gg.GGUFReader(str(net.n.MODEL)).tensors}
    table = tables[net.a.d.bits.VOCAB]
    v = gg.dequantize(
        table.data.reshape(131072, -1)[list(net.a.IDS)], table.tensor_type
    ).astype("d")
    v *= tables["output_norm.weight"].data.ravel()
    target = np.zeros(len(v))
    target[:2] = [0.5, -0.5]
    out = v.T @ np.linalg.solve(v @ v.T, target)
    if not np.allclose(v @ out, target):
        raise ValueError("Unstable output directions")
    return out


def solve(x, guards, scores, shuffle):
    import numpy as np

    if (
        len(scores) != len(x)
        or len(x) % 4
        or len(guards) >= x.shape[1]
        or guards.shape[1] != x.shape[1]
    ):
        raise ValueError("Need complete groups and matching guards")
    q = np.linalg.qr(guards.T, mode="reduced")[0]
    z = x - (x @ q) @ q.T
    scale = np.linalg.norm(z) / math.sqrt(len(x))
    if not scale > 0:
        raise ValueError("Degenerate features")
    z /= scale
    offsets = -np.array(scores, dtype="d").reshape(-1, 4).mean(axis=1)
    truth = offsets.repeat(4)
    if shuffle:
        rng = np.random.default_rng(SEED)
        order = rng.permutation(len(offsets))
        out = offsets.copy()
        out[order] = offsets[np.roll(order, 1)]
        offsets = out
    target = offsets.repeat(4)
    vec = z.T @ np.linalg.solve(z @ z.T + RIDGE * np.eye(len(x)), target) / scale
    if not np.isfinite(vec).all() or np.max(abs(guards @ vec)) > 1e-6:
        raise ValueError("Projection failed")
    left = vec.astype("<f2")
    applied = left.astype("d")
    return left, {
        "guard": float(np.max(abs(guards @ applied))),
        "error": float(np.sqrt(np.mean((x @ applied - truth) ** 2))),
    }


def checked(file=DONE):
    data = m.load(file, config())
    if set(data) != set(ARMS) or len({info["sha256"] for info in data.values()}) != len(
        ARMS
    ):
        raise ValueError("Wrong files")
    for k, v in data.items():
        if (
            checksum(path(k)) != v["sha256"]
            or path(k).stat().st_size != v["bytes"]
            or v["params"] != (2 * D + (0 if k == SOLO else 49152))
            or not 0 <= v["guard"] < 1
            or not 0 <= v["error"] < 1e4
        ):
            raise ValueError("Invalid edit")
    return data


def fit():
    if DONE.exists():
        checked()
        return
    import numpy as np

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    cfg = config()
    gg = bit_tensors.library()
    data = {k: captured(k) for k in SOURCES}
    basis = direction(gg)
    assets = load(gg, t.adapter(PATCH))
    if set(assets) != {f"blk.20.ffn_down.weight.lora_{s}" for s in "ab"}:
        raise ValueError("Unexpected interaction layer")
    files = {}
    for k in ARMS:
        src = PLAIN if k == SOLO else PATCH
        states = np.memmap(
            trace(src), mode="r", dtype="<f4", shape=(N + 512, 2 * D)
        ).astype("d")
        h = states[:, :D]
        x = h[:N] / np.sqrt(np.mean(states[:N, D:] ** 2, axis=1, keepdims=True) + 1e-5)
        scores = [s[0] - s[1] for _, _, s in data[src]["rows"][:N]]
        v, stats = solve(x, h[N:], scores, k == MIX)
        mats = {} if k == SOLO else dict(assets)
        mats["blk.25.ffn_down.weight.lora_a"] = v[None, :]
        mats["blk.25.ffn_down.weight.lora_b"] = (basis[:, None] / 8).astype("<f2")
        if not all(np.isfinite(u).all() and u.any() for u in mats.values()):
            raise ValueError("Invalid factors")
        save_adapter(gg, path(k), mats, len(mats))
        files[k] = {
            **stats,
            "bytes": path(k).stat().st_size,
            "params": sum(u.size for u in mats.values()),
            "sha256": checksum(path(k)),
        }
    m.save(DONE, cfg, files, checked)
    print(
        "Verified preference corrections",
        [(k, round(v["error"], 4)) for k, v in files.items()],
        flush=True,
    )


def deployed(k):
    info = checked()
    base = PATCH if k in (PATCH, BOTH, MIX) else PLAIN
    cfg = setup(base)
    return {
        **cfg,
        "file": k,
        "adapter": info[k]["sha256"] if k in ARMS else cfg["base"]["adapter"],
        "fit": read(DONE)["digest"],
    }


def verified(k, file=None):
    data = m.load(file or marker(k), deployed(k))
    rows = data["rows"]
    if len(rows) != N * len(SPLITS) or not 0 < data["seconds"] < 1e6:
        raise ValueError("Incomplete preference trial")
    if k in SOURCES and rows[:N] != captured(k)["rows"][:N]:
        raise ValueError("Changed calibration measurements")
    if k != PLAIN:
        prior = read(marker(PLAIN))["data"]["rows"]
        if [z[0] for z in rows] != [z[0] for z in prior]:
            raise ValueError("Different prompts")
        if k == t.RESET and rows != verified(PLAIN)["rows"]:
            raise ValueError("Restoration failed")
    return data


def trial(k):
    dest = marker(k)
    if dest.is_file():
        verified(k)
        return
    cfg = deployed(k)
    batch = [q for panel in items().values() for q in panel]
    data = execute(batch, path(k) if k in ARMS else t.adapter(k), False, dest)
    m.save(dest, cfg, data, lambda f: verified(k, f))
    print("Verified", k, len(batch), "independent choices", flush=True)


def jobs():
    from campaign import Work

    start = (*net.n.job().command[:-1], "dense_preference.py")
    for k in SOURCES:
        yield Work(
            "preference-train-" + k,
            capture_file(k),
            (*start, "capture", k),
            (t.marker(t.RESET),),
        )
    yield Work(
        "preference-fit",
        DONE,
        ("./torch-run", "dense_preference.py", "fit"),
        tuple(capture_file(k) for k in SOURCES),
    )
    prev = DONE
    for k in ORDER:
        yield Work("preference-score-" + k, marker(k), (*start, "trial", k), (prev,))
        prev = marker(k)


if __name__ == "__main__":
    {"capture": capture, "fit": fit, "trial": trial}[sys.argv[1]](*sys.argv[2:])
