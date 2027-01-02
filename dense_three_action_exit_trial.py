"""Load and time independent prefix GGUFs with one teacher-trained layer per model."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_action_exit_fit as f
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
a, n, p, q = f.a, f.n, f.p, f.q
t = a.t
ROOT = a.ROOT / "physical"
SAMPLE = 3
CPU, GPU = t.BACKENDS


def program(kind):
    code = a.z.program(kind)
    for old, new in [
        (
            "depth==15 || depth==11 || depth==12",
            "depth==4 || depth==7 || depth==9 || depth==11",
        ),
        ("layer==10 && layer<depth", "layer==depth-1"),
    ]:
        if code.count(old) != 1:
            raise ValueError("Unexpected exit code")
        code = code.replace(old, new)
    return code


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)
z = isolated(a.z)
z.native = native
z.DEPTH = {**z.DEPTH, **{d: d for d in a.DEPTHS}}


def settings(device):
    if device == CPU:
        return [(d, f.BASE) for d in (11, 4, 7, 9)]
    if device == GPU:
        return [(d, arm) for d in (11, 4, 7, 9) for arm in f.ARMS]
    raise ValueError("Unexpected device")


def forms(device):
    settings(device)
    return a.DEV if device == CPU else a.TEST


def sample(device):
    return SAMPLE if device == CPU else q.N


def rows(device, s):
    if s not in forms(device):
        raise ValueError("Not a trial form")
    return [v for v in a.panel(s) if v.pair < sample(device)]


@cache
def inputs(device):
    return [key for s in forms(device) for key in p.all_requests(rows(device, s))]


@cache
def tokenized(device):
    """Use recorded tokenizer outputs. The native encoder accepts UTF-8 bytes."""
    expected = []
    for s in forms(device):
        ref = a.h if device == CPU else a.source()
        ref.checked(s)
        stored = n.check_rows(ref.marker(s), ref.STORAGE, len(a.requests(s)))[0]
        ids = dict(zip(a.requests(s), stored, strict=True))
        expected.extend(ids[k] for k in p.all_requests(rows(device, s)))
    return expected


def marker(device, i):
    if i not in range(len(settings(device)) + 1):
        raise ValueError("Invalid deployment")
    return ROOT / device / f"trial-{i}.json"


def condition(device, i):
    order = settings(device)
    return order[i] if 0 <= i < len(order) else order[0] if i == len(order) else None


def config(device, i):
    d, arm = condition(device, i)
    stage = f.BASE if arm == f.BASE else f.POOL
    f.checked(stage)
    return {
        "script": checksum(SCRIPT),
        "native": native.built(),
        "runner": checksum(t.SCRIPT),
        "export": checksum(a.z.SCRIPT),
        "source": t.checked(t.CPU)[a.z.EDGE][0],
        "fit": read(f.marker(stage))["digest"],
        "head": checksum(f.head(d, arm)),
        "data": a.validate(),
        "inputs": len(inputs(device)),
        "depth": d,
        "arm": arm,
        "index": i,
        "backend": device,
    }


def play(cases, actions):
    lookup = dict(zip(p.all_requests(cases), actions, strict=True))
    first = [lookup[k] for k in q.first(cases)]
    follow = [lookup[k] for k in q.advance(cases, first)]
    return q.score(cases, first, follow), first, follow


def episodes(device, actions):
    out = {}
    start = 0
    for s in forms(device):
        cases = rows(device, s)
        size = len(p.all_requests(cases))
        out[s] = play(cases, actions[start : start + size])
        start += size
    if start != len(actions):
        raise ValueError("Unexpected turn count")
    return out


@cache
def checked(device, i, file=None):
    dest = marker(device, i)
    cfg = config(device, i)
    info, hashes = n.STORE.load(file or dest, cfg)
    if hashes != n.hashes(dest):
        raise ValueError("Changed physical benchmark")
    count = len(inputs(device))
    ids, sec, rss = n.check_rows(dest, n.FLOATS.size, count)
    if ids != tokenized(device):
        raise ValueError("Changed token stream")
    base = cfg["source"]
    for k in ("parameters", "bytes"):
        if not 0 < info[k] <= base[k] or (cfg["depth"] < 11 and info[k] >= base[k]):
            raise ValueError("Unexpected physical size")
    if cfg["depth"] == 11 and info != base:
        raise ValueError("Source model mismatch")
    raw = dest.with_suffix(".bin").read_bytes()[:-16]
    if (
        i == len(settings(device))
        and raw != marker(device, 0).with_suffix(".bin").read_bytes()[:-16]
    ):
        raise ValueError("Different scores on restoration")
    replies = [
        f.c.orig.act(v) for v in n.FLOATS.iter_unpack(raw[: n.FLOATS.size * count])
    ]
    return info, episodes(device, replies), sec, rss


def validate(device):
    records = {}
    sizes = {}
    for i, (d, arm) in enumerate(settings(device)):
        info, values, sec, rss = checked(device, i)
        if sizes.setdefault(d, info) != info:
            raise ValueError("Backbone changed within depth")
        records[d, arm] = (info, values, sec, rss)
    for k in ("parameters", "bytes"):
        series = [sizes[d][k] for d in a.DEPTHS]
        if series != sorted(set(series)):
            raise ValueError("Cut did not save space")
    if checked(device, len(settings(device)))[:2] != checked(device, 0)[:2]:
        raise ValueError("Failed restoration")
    return records


def run(device, i):
    dest = marker(device, i)
    if dest.exists():
        return checked(device, i)
    cfg = config(device, i)
    d, arm = condition(device, i)
    m = isolated(t)
    m.inputs = inputs
    m.z = z
    m.f = SimpleNamespace(BASE=arm, head=lambda kind: f.head(d, kind))
    m.dest = lambda dev, depth: dest.with_suffix(".bin")
    with (
        z.export.engine().active(a.h.MODEL) as files,
        z.opened(files, d) as (paths, info),
    ):
        print("Loaded", d, arm, info["bytes"] + n.HEAD, flush=True)
        hashes = m.bench(device, d, paths)
    n.STORE.save(dest, cfg, [info, hashes], lambda tmp: checked(device, i, tmp))
    _, data, sec, rss = checked(device, i)
    print(
        "Verified cut",
        d,
        arm,
        round(sec, 3),
        round(rss, 2),
        [sum(y for _, y in vals[0].values()) for vals in data.values()],
        flush=True,
    )
    if i == len(settings(device)):
        validate(device)


def jobs():
    from campaign import Work

    yield from f.jobs()
    old = a.z.job()
    yield replace(
        old,
        key="portable-exit-loader",
        marker=native.BUILD,
        command=(*old.command[:-1], SCRIPT.name, "build"),
        requires=(a.z.native.BUILD,),
    )
    yield Work(
        "portable-exit-pilot",
        marker(CPU, len(settings(CPU))),
        ("flock", ".local/exit-depth.lock", "python3", "-Bu", SCRIPT.name, CPU),
        (native.BUILD, f.marker(f.BASE)),
    )
    job = n.z.trial.prior.job()
    prev = marker(CPU, len(settings(CPU)))
    for i in range(len(settings(GPU)) + 1):
        dest = marker(GPU, i)
        yield replace(
            job,
            key=f"portable-exit-export-{i}",
            marker=dest,
            command=(*job.command[:-2], SCRIPT.name, GPU, str(i)),
            requires=(prev, f.marker(f.POOL), a.marker(a.TEST[-1])),
        )
        prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            native.build()
            native.built()
        elif sys.argv[1:] == [CPU]:
            for i in range(len(settings(CPU)) + 1):
                run(CPU, i)
        else:
            if sys.argv[1] != GPU:
                raise ValueError("Unknown test")
            run(GPU, int(sys.argv[2]))
