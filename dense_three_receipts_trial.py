"""Free decode each answer over the full vocabulary under the physical, edited, and rollback models."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_map as fit
from binding_portable import checksum
from memory_watch import prepare_student
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
q, n, z, b, trace = fit.q, fit.n, fit.z, fit.b, fit.trace
ROOT = q.ROOT / "generation"
CPU, GPU = BACKENDS = ("cpu", "gpu")
LONG, SWAP, SHORT, RESTORE = ("all15", "swap11", "only11", "restore")
PILOT = (LONG, SHORT, fit.FULL, SWAP, RESTORE)
ORDER = (LONG, SWAP, SHORT, *fit.ARMS, RESTORE)
SAMPLE = 3


def arms(device):
    if device not in BACKENDS:
        raise ValueError("Unknown device")
    return PILOT if device == CPU else ORDER


def mode(a):
    if a in fit.ARMS:
        return fit.head(a)
    if a == SWAP:
        return "swap"
    if a in (LONG, SHORT, RESTORE):
        return "plain"
    raise ValueError("Unknown language test")


def variant(a):
    return z.FULL if a in (LONG, SWAP, RESTORE) else z.EDGE


def cases(device, s):
    rows = q.panel(s)
    return rows if device == GPU else [r for r in rows if r.pair < SAMPLE]


def marker(device, a):
    if a not in arms(device):
        raise ValueError("Wrong generation")
    return ROOT / device / (a + ".json")


def cost(a):
    d = q.t.checked(q.t.GPU)[variant(a)][0]
    return d["parameters"] + (fit.COUNT if a in fit.ARMS else 0), d["bytes"] + (
        fit.SIZE if a in fit.ARMS else 0
    )


def config(device, a):
    fit.checked()
    return {
        "script": checksum(SCRIPT),
        "native": b.native.built(),
        "task": q.validate(),
        "material": read(fit.DONE)["digest"],
        "runner": checksum(trace.SCRIPT),
        "source": checksum(n.z.SCRIPT),
        "body": q.t.checked(q.t.GPU)[variant(a)][0],
        "action": a,
        "device": device,
        "map": checksum(fit.head(a)) if a in fit.ARMS else None,
        "sample": SAMPLE,
    }


def generate(device, a, d, paths, prompts):
    if device == CPU:
        trace.execute(d, paths, prompts, mode(a))
        return
    v = [n.prior.encode(x) for x in prompts]
    v += [v[i] for i in n.z.trial.stage.b.d.source.repeats(len(v))]
    prepare_student([SCRIPT.name])
    tmp, _ = n.z.trial.prior.parent.prior.h.s.old.t.t.execute(
        26 - z.DEPTH[variant(a)], paths, v, b.native.EXE, d, mode(a)
    )
    Path(str(tmp) + ".ids").replace(d.with_suffix(".ids"))
    tmp.replace(d)


def episode(device, a, s, paths=None):
    d = marker(device, a)
    inputs = cases(device, s)
    asks = q.first(inputs)
    turns = []
    requests = []
    actions = []
    hashes = []
    seconds = peak = 0
    for j in (0, 1):
        if j:
            asks = q.advance(inputs, turns[0])
        if not asks:
            turns.append([])
            continue
        target = d.with_name(f"{a}-{s}-{j}.bin")
        if paths is not None:
            generate(device, a, target, paths, asks)
        replies, ids, generated, sec, rss = n.z.collect(target, len(asks))
        requests.extend(ids)
        turns.append(replies)
        actions.extend(generated)
        seconds += sec
        peak = max(peak, rss)
        hashes.append([digest(asks), *n.hashes(target)])
    return hashes, (q.score(inputs, *turns), *turns, requests, actions, seconds, peak)


@cache
def checked(device, a, file=None):
    doc = n.STORE.load(file or marker(device, a), config(device, a))
    results = {}
    for s in q.TEST:
        hashes, values = episode(device, a, s)
        if doc[s] != hashes:
            raise ValueError("Changed generated answers")
        if a != LONG:
            old = checked(device, LONG)[s]
            k = len(cases(device, s))
            if old[3][:k] != values[3][:k]:
                raise ValueError("Changed initial tokens")
            if a == RESTORE and old[:5] != values[:5]:
                raise ValueError("Generation rollback failed")
        results[s] = values
    return results


def run(device, a):
    dest = marker(device, a)
    if dest.exists():
        return checked(device, a)
    cfg = config(device, a)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (
        z.export.engine().active(z.f.MODEL) as files,
        z.opened(files, variant(a)) as (paths, body),
    ):
        if body != cfg["body"]:
            raise ValueError("Wrong physical decoder")
        doc = {s: episode(device, a, s, paths)[0] for s in q.TEST}
    n.STORE.save(dest, cfg, doc, lambda path: checked(device, a, path))
    print(
        "Verified full vocabulary",
        device,
        a,
        cost(a),
        [
            (s, sum(v for _, v in x[0].values()), sum(last for _, _, last in x[1]))
            for s, x in checked(device, a).items()
        ],
        flush=True,
    )


def jobs():
    from campaign import Work

    yield b.job()
    yield trace.job()
    yield fit.job()
    start = n.z.trial.prior.job()
    prev = fit.DONE
    for a in ORDER:
        yield replace(
            start,
            key="receipts-open-gpu-" + a,
            marker=marker(GPU, a),
            command=(*start.command[:-2], SCRIPT.name, GPU, a),
            requires=(prev,),
        )
        prev = marker(GPU, a)
    yield Work(
        "receipts-open-preview",
        marker(CPU, RESTORE),
        ("flock", ".local/open-receipts.lock", "python3", "-Bu", SCRIPT.name, CPU),
        (fit.DONE,),
    )
    teacher = q.p.job()
    yield replace(
        teacher,
        key="receipts-open-teacher",
        marker=q.reference(q.SHIFT).marker(q.p.ref.LONG),
        command=(*teacher.command[:-2], SCRIPT.name, "teacher"),
        requires=(prev, teacher.marker),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == [CPU]:
            for a in PILOT:
                run(CPU, a)
        elif sys.argv[1:] == ["teacher"]:
            q.validate()
            teacher = q.p.ref.teach_large.LargeTeacher(
                context=1024, memory_fraction=0.695
            )
            for m in q.p.ref.MODES:
                for s in q.TEST:
                    ref = q.reference(s)
                    ref.ROOT.mkdir(exist_ok=True, parents=True)
                    ref.run(m, teacher)
        else:
            run(*sys.argv[1:])
