"""Reload each attention layout in the frozen Joint command decoder."""

import re
import sys
from pathlib import Path

import dense_three_bridge_report as bridge
import dense_three_gqa as g
import dense_three_span_trial as x
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
t, e = x.t, x.edit


def marker(arm):
    if arm == g.BASE:
        return x.stage().marker(e.BOTH)
    if arm not in g.ORDER:
        raise ValueError("Bad group trial")
    return g.ROOT / (arm + ".json")


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "arm": arm,
        "joint": x.config(e.BOTH),
        "base": read(marker(g.BASE))["digest"],
        "export": read(g.READY)["digest"],
        "file": g.deployment(arm)[1],
    }


def memory(arm, text):
    expected = 4 if arm in g.CUTS else 8
    for name, count in (("n_head", 4 * expected), ("n_head_kv", expected)):
        if re.findall(r"\b" + name + r"\s*=\s*(\d+)", text) != [str(count)]:
            raise ValueError("Unexpected deployed head counts")
    cache = re.findall(r"CUDA0 KV buffer size =\s*([0-9.]+) MiB", text)
    if len(cache) != 1 or float(cache[0]) != 38 * expected / 8:
        raise ValueError("Unexpected device cache size")
    return (float(cache[0]), *bridge.memory(text))


def buffers(arm):
    return memory(arm, marker(arm).with_suffix(".log").read_text(errors="replace"))


def checked(arm, file=None):
    if arm == g.BASE:
        buffers(arm)
        return x.checked(e.BOTH)
    p = marker(arm)
    doc = t.j.c.load(file or p, config(arm))
    raw = p.with_suffix(".bin")
    if (
        checksum(raw) != doc["sha"]
        or not 0 < doc["seconds"] < 7200
        or list(buffers(arm)) != doc["buffers"]
    ):
        raise ValueError("Changed deployment record")
    result = t.b.parse(raw.read_bytes(), x.N)
    if arm == g.RESET and result[0] != checked(g.BASE)[0]:
        raise ValueError("Joint replies changed on restoration")
    return result


def run(arm):
    p = marker(arm)
    if p.is_file():
        return checked(arm)
    cfg = config(arm)
    n, ref, files, _ = g.deployment(arm)
    verify = t.t.c.tr.r.t.a.verify
    verify(ref, files)
    seq = x.inputs()
    vector = e.path(e.BOTH)
    if checksum(vector) != cfg["joint"]["weight"]:
        raise ValueError("Changed Joint weights")
    tmp, sec = t.t.execute(
        n,
        files,
        seq + [seq[i] for i in t.b.d.source.repeats(x.N)],
        x.stage().binary(t.MAIN),
        p,
        vector,
    )
    verify(ref, files)
    if checksum(vector) != cfg["joint"]["weight"]:
        raise ValueError("Joint weights changed during evaluation")
    doc = {"sha": checksum(tmp), "seconds": sec, "buffers": list(buffers(arm))}
    tmp.replace(p.with_suffix(".bin"))
    t.j.c.save(p, cfg, doc, lambda f: checked(arm, f))
    print("Verified command and reasoning replies", arm, x.N, round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    deps = [g.READY, marker(g.BASE), x.stage().marker(e.RESET)]
    for arm in g.ORDER[1:]:
        yield Work(
            "group-test-" + arm,
            marker(arm),
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(marker(arm))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
