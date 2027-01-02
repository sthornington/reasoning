"""Fresh-process, matched-action tests of three physical decoder depths."""

import os
import random
import subprocess
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_prefix as z
import dense_three_operand_eval as e
from binding_portable import checksum
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
f, n, p, q = z.f, z.n, e.p, e.q
ROOT = z.ROOT / "trial"
CPU, GPU = BACKENDS = ("cpu", "gpu")
SEED = 208463


def sample():
    rows = p.panel(p.FRESH)
    kinds = {(r.system, r.user): r.skill for r in rows}
    keys = q.first(rows)
    groups = [[i for i, k in enumerate(keys) if kinds[k] == name] for name in q.SKILLS]
    groups.append(list(range(len(keys), 384)))
    rng = random.Random(SEED)
    ids = [i for group in groups for i in rng.sample(group, 6)]
    rng.shuffle(ids)
    if len(ids) != 48 or len(set(ids)) != 48:
        raise ValueError("Sampling error")
    return ids


def inputs(backend):
    if backend == CPU:
        v = e.panel.requests(p.FRESH)
        return [v[i] for i in sample()]
    if backend != GPU:
        raise ValueError("Unknown backend")
    return [k for s in p.TEST for k in e.panel.requests(s)]


def marker(backend):
    if backend not in BACKENDS:
        raise ValueError("Unknown benchmark")
    return ROOT / backend / "verified.json"


def dest(backend, a):
    if a not in z.ARMS:
        raise ValueError("Wrong depth")
    return marker(backend).with_name(a + ".bin")


def config(backend):
    f.checked()
    f.c.study().checked(f.MODEL, f.c.DEEP)
    if f.c.location(f.MODEL, f.c.DEEP) != z.SITE:
        raise ValueError("Changed site")
    return {
        "script": checksum(SCRIPT),
        "cut": checksum(z.SCRIPT),
        "pack": checksum(z.pack.SCRIPT),
        "native": z.native.built(),
        "source": z.export.engine().deployment(f.MODEL)[1],
        "head": checksum(f.head(f.BASE)),
        "panel": digest(inputs(backend)),
        "backend": backend,
        "depths": z.DEPTH,
        "seed": SEED,
        "fresh": read(e.marker(p.FRESH))["digest"],
    }


def bench(backend, a, paths):
    d = dest(backend, a)
    d.parent.mkdir(parents=True, exist_ok=True)
    v = [n.prior.encode(k) for k in inputs(backend)]
    v += [v[i] for i in n.z.trial.stage.b.d.source.repeats(len(v))]
    if backend == GPU:
        prepare_student([SCRIPT.name])
        run = n.z.trial.prior.parent.prior.h.s.old.t.t.execute
        tmp, _ = run(26 - z.DEPTH[a], paths, v, z.native.EXE, d, f.head(f.BASE))
    else:
        tmp = d.with_suffix(".partial")
        lib = n.z.trial.stage.b.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            LD_LIBRARY_PATH=str(lib) + os.pathsep + os.getenv("LD_LIBRARY_PATH", ""),
        )
        feed = (
            str(len(v))
            + "\n"
            + "".join(" ".join(map(str, [len(row), *row])) + "\n" for row in v)
        )
        log = d.with_suffix(".log")
        with log.open("wb") as out:
            subprocess.run(
                [z.native.EXE, *paths, tmp, "3", f.head(f.BASE)],
                input=feed,
                text=True,
                stderr=out,
                env=env,
                check=True,
            )
        if f"offloaded {z.DEPTH[a] + 1}/" in log.read_text(errors="replace"):
            raise ValueError("Unexpected GPU")
    Path(str(tmp) + ".ids").replace(d.with_suffix(".ids"))
    tmp.replace(d)
    n.check_rows(d, n.FLOATS.size, len(inputs(backend)))
    return n.hashes(d)


def validate(backend, records):
    if set(records) != set(z.ARMS):
        raise ValueError("Incomplete depth sequence")
    ref = z.export.engine().deployment(f.MODEL)[1]
    if any(records[a][0] != ref for a in (z.FULL, z.RESTORE)):
        raise ValueError("Full weight drift")
    for key in ("bytes", "parameters"):
        if not 0 < records[z.EDGE][0][key] < records[z.BUFFER][0][key] < ref[key]:
            raise ValueError("Nondecreasing cost")
    base = dest(backend, z.FULL)
    count = len(inputs(backend))
    out = {}
    first = base.read_bytes()[:-16]
    ids = None
    for a in z.ARMS:
        fn = dest(backend, a)
        if n.hashes(fn) != records[a][1]:
            raise ValueError("Changed deployment results")
        tokens, sec, rss = n.check_rows(fn, n.FLOATS.size, count)
        if ids is None:
            ids = tokens
        if tokens != ids:
            raise ValueError("Input drift")
        data = fn.read_bytes()[:-16]
        if a == z.RESTORE and data != first:
            raise ValueError("Rollback failed")
        scores = list(n.FLOATS.iter_unpack(data[: n.FLOATS.size * count]))
        actions = [f.c.orig.act(x) for x in scores]
        error = max(
            abs(x - y)
            for src, now in zip(
                n.FLOATS.iter_unpack(first), n.FLOATS.iter_unpack(data), strict=True
            )
            for x, y in zip(src, now, strict=True)
        )
        out[a] = (records[a][0], actions, sec, rss, error)
    if backend == CPU:
        cpu_tokens = n.check_rows(e.cap.marker(p.FRESH), e.cap.STORAGE, 384)[0]
        if [cpu_tokens[i] for i in sample()] != ids:
            raise ValueError("Unmatched CPU prompts")
        raw = e.marker(p.FRESH).with_suffix(".bin").read_bytes()
        expected = [
            f.c.orig.act(n.FLOATS.unpack_from(raw, i * n.FLOATS.size)) for i in sample()
        ]
        if out[z.FULL][1] != expected:
            raise ValueError("Unreproduced CPU decisions")
    else:
        old = f.c.study().checked(f.MODEL, f.c.DEEP)
        for i, s in enumerate(p.TEST):
            replies = out[z.FULL][1][i * 384 : (i + 1) * 384]
            if old[s][3][:288] != ids[i * 384 : i * 384 + 288] or old[s][:3] != e.play(
                s, replies
            ):
                raise ValueError("Unreproduced GPU policy")
    return out


@cache
def checked(backend, file=None):
    return validate(backend, n.STORE.load(file or marker(backend), config(backend)))


def run(backend):
    d = marker(backend)
    if d.exists():
        return checked(backend)
    cfg = config(backend)
    results = {}
    with z.export.engine().active(f.MODEL) as files:
        for a in z.ARMS:
            with z.opened(files, a) as (paths, record):
                print("Loaded", backend, a, record["bytes"] + n.HEAD, flush=True)
                results[a] = [record, bench(backend, a, paths)]
    if cfg != config(backend):
        raise ValueError("Changed inputs")
    n.STORE.save(d, cfg, results, lambda path: checked(backend, path))
    values = checked(backend)
    for a, (record, replies, sec, rss, err) in values.items():
        print(
            "Verified",
            a,
            sum(x == y for x, y in zip(values[z.FULL][1], replies, strict=True)),
            len(replies),
            round(sec, 3),
            round(rss, 1),
            err,
            flush=True,
        )


def jobs():
    from campaign import Work

    yield z.job()
    yield Work(
        "action-prefix-cpu",
        marker(CPU),
        ("flock", ".local/action-prefix.lock", "python3", "-Bu", SCRIPT.name, CPU),
        (z.native.BUILD, e.job().marker),
    )
    prev = n.z.trial.prior.job()
    yield replace(
        prev,
        key="action-prefix-gpu",
        marker=marker(GPU),
        command=(*prev.command[:-2], SCRIPT.name, GPU),
        requires=(marker(CPU),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
