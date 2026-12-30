"""Compare deployable edits with native, active, combined and permuted guards."""

import math
import sys
from pathlib import Path

import dense_interior_fit as interior
import dense_live_guard as g
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p, f, tools = g.p, g.f, g.previous
PLAIN, FULL, RESET = p.PLAIN, g.FULL, p.t.RESET
ORDER = (PLAIN, FULL, *g.ARMS, RESET)
SEARCH = (*g.ARMS, RESET)
ROOT = g.ROOT / "trial"


def panels():
    prior = p.items()
    later = interior.t.panels()
    return [prior[p.A], prior[p.B], later[interior.t.A], later[interior.t.B]]


def adapter(k, tool=False):
    if k not in (SEARCH if tool else ORDER):
        raise ValueError("Unknown guard")
    if k in g.ARMS:
        return g.path(k, tool)
    if tool:
        return tools.path(tools.RESET)
    return f.path(FULL) if k == FULL else None


def marker(k, tool=False):
    adapter(k, tool)
    return ROOT / (k + ("-tools" if tool else "") + ".json")


def setup(k):
    file = adapter(k)
    info = g.checked()["files"]
    if k in g.ARMS and info[k]["standalone"] != checksum(file):
        raise ValueError("Wrong guard")
    if k == FULL and f.checked()[FULL]["sha256"] != checksum(file):
        raise ValueError("Changed previous fit")
    return {
        "driver": checksum(Path(__file__)),
        "fit": read(g.DONE)["digest"],
        "file": k,
        "adapter": checksum(file) if file else None,
        "deployment": p.net.config(PLAIN),
        "observer": checksum(p.net.n.EXE),
        "prompts": digest([q.prompt for panel in panels() for q in panel]),
    }


def baseline():
    def rows(file):
        doc = read(file)
        if digest(doc["data"]) != doc["digest"]:
            raise ValueError("Changed baseline")
        return doc["data"]["rows"]

    return (
        rows(p.marker(p.PLAIN))[2 * p.N :]
        + rows(interior.marker(interior.BASE))[p.N : 3 * p.N]
    )


def verified(k, file=None):
    data = p.m.load(file or marker(k), setup(k))
    base = baseline()
    rows = data["rows"]
    if (
        len(rows) != 4 * p.N
        or [r[0] for r in rows] != [r[0] for r in base]
        or any(
            len(v) != len(p.net.a.IDS) or not all(map(math.isfinite, v))
            for _, _, v in rows
        )
        or not 0 < data["seconds"] < 1e6
        or k in (PLAIN, RESET)
        and rows != base
        or k == FULL
        and rows[: 2 * p.N] != read(f.marker(FULL))["data"]["rows"][2 * p.N :]
    ):
        raise ValueError("Different questions or failed replay")
    return data


def config(k, mode):
    cfg = tools.original.config(tools.original.RESET, mode)
    if k != RESET:
        cfg.update(adapter=g.checked()["files"][k]["tool"])
    return dict(
        cfg,
        role="live-guard-" + k,
        driver=checksum(Path(__file__)),
        fit=read(g.DONE)["digest"],
    )


def checked(k, mode="tools", file=None):
    doc = read(file or marker(k, True))
    scores = tools.t.groups(doc, config(k, mode))
    if k == RESET and tools.t.replay(doc, "direct") != tools.t.replay(
        read(tools.original.REFERENCE), "direct"
    ):
        raise ValueError("Changed original tool actions")
    return scores


def run(k, kind):
    if kind not in ("tools", "scores"):
        raise ValueError("Unknown test")
    ROOT.mkdir(parents=True, exist_ok=True)
    is_tool = kind == "tools"
    dest = marker(k, is_tool)
    if dest.exists():
        (checked if is_tool else verified)(k)
        return
    if is_tool:
        tools.t.evaluate(
            k, "tools", p.net.n.MODEL, dest, adapter(k, True), config, checked
        )
    else:
        cfg = setup(k)
        data = p.execute(
            [q for group in panels() for q in group], adapter(k), False, dest
        )
        p.m.save(dest, cfg, data, lambda tmp: verified(k, tmp))
        print("Verified protection", k, len(data["rows"]), flush=True)


def jobs():
    from campaign import Work

    prev = g.DONE
    for kind, series in (("scores", ORDER), ("tools", SEARCH)):
        for k in series:
            file = marker(k, kind == "tools")
            yield Work(
                "live-guard-" + kind + "-" + k,
                file,
                (*p.net.n.job().command[:-1], "dense_live_trial.py", k, kind),
                (prev, interior.marker(interior.RESET)),
            )
            prev = file


if __name__ == "__main__":
    run(*sys.argv[1:])
