"""Physical runs of each reduced tokenizer. Each process reopens just its own files."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_lexicon_audit as u
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
lex, t, n, a = u.lex, u.t, u.n, u.a
ROOT = lex.ROOT / "deployment"
CPU, GPU = t.CPU, t.GPU
ORDER = (lex.BASE, lex.USED, lex.LOW, lex.BASE)
DEPTHS = (9, 4)
GROUP = u.h.ALL[0]
DRAWS = 2


def count(device):
    if device not in t.t.BACKENDS:
        raise ValueError("Unknown device")
    return DRAWS if device == CPU else a.q.N


@cache
def cases(device, s):
    if s not in a.TEST:
        raise ValueError("Unknown wording")
    return [x for x in a.panel(s) if x.pair < count(device)]


@cache
def sample(device):
    inputs = [x for s in a.TEST for x in a.p.all_requests(cases(device, s))]
    idx = {k: i for i, k in enumerate(u.panels()[GROUP])}
    if len(inputs) != count(device) * 48 or len(set(inputs)) != len(inputs):
        raise ValueError("Incomplete cases")
    return inputs, tuple(idx[k] for k in inputs)


def marker(device, d, i):
    count(device)
    if i not in range(len(ORDER)) or d not in DEPTHS:
        raise ValueError("Unknown deployment")
    return ROOT / device / str(d) / f"{i}.json"


def config(device, d, i):
    marker(device, d, i)
    arm = ORDER[i]
    u.checked(arm)
    t.f.checked(t.f.POOL)
    return {
        "script": checksum(SCRIPT),
        "native": u.lib.native.built(),
        "runner": checksum(t.t.SCRIPT),
        "audit": read(u.marker(arm))["digest"],
        "reference": t.validate(CPU)[d, t.f.BASE][0],
        "head": checksum(t.f.head(d, t.f.POOL)),
        "device": device,
        "depth": d,
        "step": i,
        "inputs": len(sample(device)[0]),
    }


def play(device, scores):
    actions = [t.f.c.orig.act(z) for z in scores]
    values = {}
    start = 0
    for s in a.TEST:
        part = cases(device, s)
        stop = start + len(a.p.all_requests(part))
        values[s] = t.play(part, actions[start:stop])
        start = stop
    if start != len(actions):
        raise ValueError("Wrong number of actions")
    return values


@cache
def checked(device, d, i, file=None):
    path = marker(device, d, i)
    cfg = config(device, d, i)
    info, hashes = n.STORE.load(file or path, cfg)
    arm = ORDER[i]
    ref = cfg["reference"]
    if hashes != n.hashes(path) or info["adapter"] != ref["adapter"]:
        raise ValueError("Changed loaded weights or outputs")
    main, rows, ids, _ = u.checked(arm)
    if d == 9 and info != main:
        raise ValueError("Audit file changed")
    if arm == lex.BASE:
        if info != ref:
            raise ValueError("Original was not reproduced")
    elif info["parameters"] != ref["parameters"] - (
        lex.N - lex.K
    ) * n.D or not 0 < info["bytes"] <= ref["bytes"] - lex.QROW * (lex.N - lex.K):
        raise ValueError("Invalid vocabulary cut")
    indices = sample(device)[1]
    tokens, sec, rss = n.check_rows(path, n.FLOATS.size, len(indices))
    if tokens != [ids[GROUP][j] for j in indices] or any(
        k >= len(rows) for seq in tokens for k in seq
    ):
        raise ValueError("Tokens changed after reopening")
    raw = path.with_suffix(".bin").read_bytes()
    scores = list(n.FLOATS.iter_unpack(raw[: len(indices) * n.FLOATS.size]))
    if (
        i == len(ORDER) - 1
        and raw[:-16] != marker(device, d, 0).with_suffix(".bin").read_bytes()[:-16]
    ):
        raise ValueError("Failed vocabulary rollback")
    if device == GPU and i == 0:
        earlier = t.settings(GPU).index((d, t.f.POOL))
        t.checked(GPU, earlier)
        if raw[:-16] != t.marker(GPU, earlier).with_suffix(".bin").read_bytes()[:-16]:
            raise ValueError("GPU reference changed")
    return info, play(device, scores), sec, rss, scores


def compare_tokens(original, other, left, right):
    stats = [[0, 0, 0, 0.0] for _ in range(2)]
    for old, new, x, y in zip(original, other, left, right, strict=True):
        out = stats[int(old != new)]
        out[0] += 1
        out[1] += t.f.c.orig.act(x) == t.f.c.orig.act(y)
        out[2] += x == y
        out[3] = max(out[3], max(abs(l - r) for l, r in zip(x, y, strict=True)))
    return stats


def compare(device, d, i):
    before = checked(device, d, 0)[4]
    after = checked(device, d, i)[4]
    indices = sample(device)[1]
    original = u.checked(lex.BASE)[3][GROUP]
    current = u.checked(ORDER[i])[3][GROUP]
    return compare_tokens(
        [original[j] for j in indices], [current[j] for j in indices], before, after
    )


def validate(device, d):
    out = [checked(device, d, i) for i in range(len(ORDER))]
    if out[0][:2] != out[-1][:2]:
        raise ValueError("Failed deployment rollback")
    return out


def run(device, d, i):
    dest = marker(device, d, i)
    if dest.exists():
        return checked(device, d, i)
    cfg = config(device, d, i)
    arm = ORDER[i]
    driver = isolated(t.t)
    driver.inputs = lambda backend: sample(backend)[0]
    driver.z = SimpleNamespace(DEPTH={d: d}, native=u.lib.native)
    driver.f = SimpleNamespace(BASE=t.f.POOL, head=lambda name: t.f.head(d, name))
    driver.dest = lambda dev, k: dest.with_suffix(".bin")
    driver.SCRIPT = SCRIPT
    with (
        t.z.export.engine().active(a.h.MODEL) as files,
        lex.opened(files, d, arm) as (cut, info, rows),
    ):
        if tuple(rows) != tuple(u.checked(arm)[1]):
            raise ValueError("Different token order")
        print("Opened", device, d, arm, info["bytes"] + n.HEAD, flush=True)
        hashes = driver.bench(device, d, cut)
    n.STORE.save(dest, cfg, [info, hashes], lambda file: checked(device, d, i, file))
    _, _, sec, rss, _ = checked(device, d, i)
    print(
        "Verified deployment",
        d,
        arm,
        round(sec, 2),
        round(rss, 1),
        compare(device, d, i),
        flush=True,
    )
    if i == len(ORDER) - 1:
        validate(device, d)


def jobs():
    from campaign import Work

    yield from u.jobs()
    prior = n.z.trial.prior.job()
    initial = u.marker(lex.USED)
    for d in DEPTHS:
        pilot = marker(CPU, d, len(ORDER) - 1)
        yield Work(
            f"portable-lexicon-pilot-{d}",
            pilot,
            (
                "flock",
                ".local/lexicon.lock",
                "python3",
                "-Bu",
                SCRIPT.name,
                CPU,
                str(d),
            ),
            (initial, t.f.marker(t.f.POOL)),
        )
        initial = pilot
        prev = pilot
        for i in range(len(ORDER)):
            path = marker(GPU, d, i)
            yield replace(
                prior,
                key=f"portable-lexicon-physical-{d}-{i}",
                marker=path,
                command=(*prior.command[:-2], SCRIPT.name, GPU, str(d), str(i)),
                requires=(prev, t.marker(GPU, len(t.settings(GPU)))),
            )
            prev = path


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 3 and sys.argv[1] == CPU:
            for i in range(len(ORDER)):
                run(CPU, int(sys.argv[2]), i)
        elif len(sys.argv) == 4 and sys.argv[1] == GPU:
            run(GPU, int(sys.argv[2]), int(sys.argv[3]))
        else:
            raise ValueError("Unsupported device or condition")
