"""Run a locked transfer test on both the deployment and the original evaluation."""

import math
import os
import sys
from pathlib import Path
from time import monotonic

import dense_polarity_fit as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, r, m = f.t, f.r, f.m
v = t.v
TOOLS = (*f.EDITS, r.RESET)
OLD = t.OLD + t.N


def marker(k, tools=False):
    if k not in (TOOLS if tools else (*f.FILES, t.TEACHER)):
        raise ValueError("Unregistered condition")
    return f.ROOT / (k + ("-tools" if tools else "") + ".json")


def items():
    _, a, b = f.panels()
    return a + b


def config(k, kind):
    info = {
        "source": checksum(Path(__file__)),
        "condition": k,
        "study": read(f.DONE)["digest"],
        "evaluation": digest([(q.prompt, q.yes) for q in items()]),
    }
    if k == t.TEACHER:
        return dict(t.config(k), **info)
    sha = v.identity(k) if k not in f.EDITS else f.files()[k]["sha256"]
    base = v.tool.config(v.tool.RESET, kind) if kind == "tools" else t.config(r.PAD)
    return dict(base, role="polarity-" + k, adapter=sha, **info)


def verified(k, file=None):
    data = m.load(file or marker(k), config(k, "scores"))
    rows = data["rows"]
    if not 0 < data["seconds"] < 1e6:
        raise ValueError("Invalid runtime")
    if k == t.TEACHER:
        if len(rows) != t.N or any(
            a not in ("YES", "NO", "")
            or type(n) is not int
            or not 1 <= n <= t.h.BUDGET
            or type(done) is not bool
            or type(closed) is not bool
            or a
            and not (done and closed)
            for a, n, done, closed in rows
        ):
            raise ValueError("Invalid generated answer")
        return data
    if len(rows) != OLD + t.N or any(
        len(s) != len(r.f.net.a.IDS) or not all(map(math.isfinite, s))
        for _, _, s in rows
    ):
        raise ValueError("Invalid score vector")
    if k in (r.PAD, r.EFFECT, r.RESET) and rows[:OLD] != t.checked(k)["rows"]:
        raise ValueError("Prior results changed")
    if k != r.PAD:
        ref = read(marker(r.PAD))
        original = ref["data"]["rows"]
        if (
            digest(ref["data"]) != ref["digest"]
            or [a[0] for a in rows] != [a[0] for a in original]
            or k == r.RESET
            and rows != original
        ):
            raise ValueError("Unmatched scores or restoration failed")
    return data


def checked(k, mode="tools", file=None):
    doc = read(file or marker(k, True))
    results = v.tool.trial.groups(doc, config(k, mode))
    old = read(marker(k))
    if (
        old["config"]["adapter"] != doc["config"]["adapter"]
        or old["config"]["model"]["model"] != doc["config"]["model"]
        or digest(old["data"]) != old["digest"]
    ):
        raise ValueError("Changed deployment")
    if k == r.RESET and v.tool.trial.replay(doc, "direct") != v.tool.trial.replay(
        read(v.marker(r.PAD, True)), "direct"
    ):
        raise ValueError("Catalog rollback failed")
    return results


def run(k, kind):
    if kind not in ("scores", "tools"):
        raise ValueError("Unknown phase")
    dest = marker(k, kind == "tools")
    if dest.exists():
        return (checked if kind == "tools" else verified)(k)
    if kind == "tools":
        return v.tool.trial.evaluate(
            k, kind, r.f.net.n.MODEL, dest, f.path(k), config, checked
        )
    cfg = config(k, kind)
    fresh = items()
    if k == t.TEACHER:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from teach_large import LargeTeacher

        engine = LargeTeacher(context=1536, memory_fraction=0.695, residuals=True)
        start = monotonic()
        rows = []
        for j in range(0, t.N, t.h.s.BATCH):
            part, _ = t.h.produce(engine, fresh[j : j + t.h.s.BATCH])
            rows.extend(part)
            print("Independent teacher replies", len(rows), flush=True)
        data = {"rows": rows, "seconds": monotonic() - start}
    else:
        data = f.p.execute(
            v.v.earlier.rows() + t.challenge() + fresh, f.path(k), False, dest
        )
    m.save(dest, cfg, data, lambda tmp: verified(k, tmp))
    print("Verified independent decisions", k, len(data["rows"]), flush=True)


def jobs():
    from campaign import Work

    cmd = r.f.net.n.job().command[:-1]
    yield Work(
        "polarity-capture",
        f.SEEN,
        (*cmd, "dense_polarity_fit.py", "capture"),
        (t.marker(r.RESET), v.marker(r.RESET, True)),
    )
    yield Work(
        "polarity-build",
        f.DONE,
        ("./torch-run", "dense_polarity_fit.py", "build"),
        (f.SEEN,),
    )
    prev = f.DONE
    for kind, keys in (("scores", f.FILES), ("tools", TOOLS)):
        for k in keys:
            dest = marker(k, kind == "tools")
            yield Work(
                "polarity-" + kind + "-" + k,
                dest,
                (*cmd, "dense_polarity_trial.py", k, kind),
                (prev,),
            )
            prev = dest
    yield Work(
        "polarity-teacher",
        marker(t.TEACHER),
        (
            "./vllm-run",
            "memory_watch.py",
            "dense_polarity_trial.py",
            t.TEACHER,
            "scores",
        ),
        (prev,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
