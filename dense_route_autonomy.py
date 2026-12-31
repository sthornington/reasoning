"""Test the six-layer CUDA change on autonomous decisions and roll it back."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import dense_joint_compact_trial as c
import dense_route_graph as g
from binding_portable import checksum
from width_study import read

r, cuda = g.u, g.u.cuda
t, u, j = c.base.s.t, c.u, c.j
SCRIPT = Path(__file__)
ROOT = cuda.ROOT / "autonomy"
ARMS = (j.JOINT, u.PACK)
TEST, RESET = "selected", "reset"


def adapter(m):
    if m not in ARMS:
        raise ValueError("Unknown adapter")
    return u.RESTORE if m == j.JOINT else u.PACK


def prior(w, m):
    return (c.base if m == j.JOINT else c.stage()).tool_marker(w, m)


def marker(w, m, mode):
    if mode not in (TEST, RESET) or w not in u.WIDTHS or m not in ARMS:
        raise ValueError("Invalid multiplication test")
    return ROOT / f"{w}-{m}-{mode}.json"


def original(w, m):
    if m == j.JOINT:
        return c.base.tool_checked(w, m)
    return c.tool_checked(w, m)


def config(w, m, mode):
    name = marker(w, m, mode).stem
    cfg = (c.base if m == j.JOINT else c).tool_config(w, m)
    if any(cfg[k] != v for k, v in c.pin(w, adapter(m)).items()):
        raise ValueError("Different file")
    return {
        **cfg,
        "role": "route-search-" + name,
        "dispatch_test": checksum(SCRIPT),
        "dispatch_mode": mode,
        "variant": cuda.checked(),
        "dispatch_check": checksum(r.SCRIPT),
        "paired": read(prior(w, m))["digest"],
    }


@contextmanager
def backend(mode):
    key = "LD_LIBRARY_PATH"
    old = os.environ.get(key)
    if mode == TEST:
        os.environ[key] = str(cuda.ROOT.resolve()) + (os.pathsep + old if old else "")
    elif mode != RESET:
        raise ValueError("Invalid backend")
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def verify_backend(log, mode, before, after):
    if mode == TEST:
        return r.observed(log)
    if mode != RESET or cuda.TAGS.encode() in log.read_bytes():
        raise ValueError("Unexpected private dispatch on rollback")
    if t.replay(before, "direct") != t.replay(after, "direct"):
        raise ValueError("Default trajectories did not repeat")
    return (0, 0)


def checked(w, m, mode, file=None):
    out = marker(w, m, mode)
    old = original(w, m)
    doc = read(file or out)
    scores = t.groups(doc, config(w, m, mode))
    counts = verify_backend(out.with_suffix(".log"), mode, read(prior(w, m)), doc)
    if mode == RESET and scores != old:
        raise ValueError("Changed scores on rollback")
    return scores, counts


def run(w, m, mode):
    out = marker(w, m, mode)
    if out.exists():
        return checked(w, m, mode)
    u.checked()
    original(w, m)
    model, edit = u.files(w, adapter(m))

    def setup(_k, _task):
        cfg = config(w, m, mode)
        if checksum(edit) != cfg["adapter"]:
            raise ValueError("Changed adapter")
        return cfg

    def verify(_k, _task, tmp):
        return checked(w, m, mode, tmp)[0]

    with backend(mode):
        t.evaluate(w, c.TOOLS, model, out, edit, setup, verify)


def jobs():
    from campaign import Work

    for w in (j.NARROW, j.WIDE):
        for mode in (TEST, RESET):
            for m in ARMS:
                deps = [cuda.DONE, u.DONE, g.marker(w), prior(w, m)]
                if mode == RESET:
                    deps += [marker(w, v, TEST) for v in ARMS]
                yield Work(
                    "route-search-" + marker(w, m, mode).stem,
                    marker(w, m, mode),
                    (*j.c.d.job().command[:-2], SCRIPT.name, w, m, mode),
                    tuple(deps),
                )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
