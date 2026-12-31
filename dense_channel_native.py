"""Test weight-only compensation against actual compact first-position interventions."""

import math
import struct
import sys
from pathlib import Path

import dense_joint_channels as a
from binding_portable import checksum
from width_study import read

n, e, c = a.n, a.e, a.c
tap = n.tap
SCRIPT = Path(__file__)
# The probe's last three experimental slots are ordinary adapter loads.
SLOTS = {e.SOFT: a.PLUS, e.HARD: a.MINUS}
FILES = tuple(SLOTS.get(m, m) for m in tap.FILES)
ORDER = tuple(SLOTS.get(m, m) for m in tap.ORDER)
CHECK = (e.START, e.BODY, *a.PAIR)
GOALS = (tap.FIRST, tap.LATER)
REPEAT = tuple(range(0, n.N, 64))


def marker(w):
    a.owner(w)
    return a.ROOT / (w + "-patch.json")


def config(w):
    return {
        "program": checksum(SCRIPT),
        "allocation": w,
        "files": read(a.DONE)["digest"],
        "fit": a.config(),
        "build": tap.built(),
        "baseline": n.p.built(),
        "order": list(ORDER),
        "inputs": c.d.PIN,
    }


def observed(path):
    rows = n.decode(path, e.WIDE)
    unit = struct.Struct("<3072f")
    stride = unit.size + n.p.REC.size
    with path.open("rb") as f:
        for item in rows:
            block = f.read(stride * len(ORDER))
            states = {
                m: unit.unpack_from(block, stride * ORDER.index(m))
                for m in (*CHECK, *GOALS)
            }
            for name in ("scores", "movement"):
                item[name] = {SLOTS.get(k, k): v for k, v in item[name].items()}
            for i, goal in enumerate(GOALS):
                item["error"][i].extend(
                    sum(
                        (v - y) ** 2
                        for v, y in zip(states[m], states[goal], strict=True)
                    )
                    for m in a.PAIR
                )
    return rows


def summary(rows):
    if len(rows) != n.N:
        raise ValueError("Incomplete cohort")
    choices = {m: [n.p.winner(v["scores"][m]) for v in rows] for m in ORDER}
    gold = n.p.g.tab.labels()[1]
    results = {}
    for m, v in choices.items():
        total = sum(z["movement"][m] for z in rows)
        flips = sum(x != y for x, y in zip(v, choices[e.HOLD], strict=True))
        results[m] = [total, flips, *n.p.g.tab.stats(choices[e.RESTORE], v, gold)]
    relative = []
    for i, m in enumerate(GOALS):
        if not results[m][0] > 0:
            raise ValueError("Empty intervention")
        line = [
            sum(z["error"][i][k] for z in rows) / results[m][0]
            for k in range(len(CHECK))
        ]
        if not all(math.isfinite(x) and x >= 0 for x in line):
            raise ValueError("Nonfinite fit")
        relative.append(line)
    return {"relative": relative, "outcomes": results}


def checked(w, file=None, verify=False):
    dest = marker(w)
    data = c.load(file or dest, config(w))
    raw = dest.with_suffix(".bin")
    if (
        data["summary"] != summary(data["rows"])
        or not 0 < data["seconds"] < 86400
        or data["reload"] != [data["rows"][i]["scores"][a.BASE] for i in REPEAT]
    ):
        raise ValueError("Changed intervention or independent reload")
    if checksum(raw) != data["hash"] or (verify and observed(raw) != data["rows"]):
        raise ValueError("Changed recorded state")
    return data


def confirm(w):
    doc = c.load(a.DONE, a.config())["files"]
    for m in FILES:
        base, adapter = a.files(w, m)
        item = doc[a.key(w, m)]
        if checksum(adapter) != item["adapter"] or (
            m == a.BASE and checksum(base) != item["model"]
        ):
            raise ValueError("Different deployment")


def independent(w, inputs):
    p = n.p
    f = marker(w).with_name(w + "-baseline.json")
    tmp, _ = n.native.execute(
        w, a.files(w, a.BASE), [inputs[i] for i in REPEAT], p.exe(p.PARENT), f
    )
    stride = p.stride(p.PARENT)
    if tmp.stat().st_size != stride * len(REPEAT):
        raise ValueError("Truncated reference")
    with tmp.open("rb") as file:
        scores = [list(p.REC.unpack(file.read(stride)[-p.REC.size :])) for _ in REPEAT]
    tmp.unlink()
    return scores


def run(w):
    dest = marker(w)
    if dest.exists():
        return checked(w, verify=True)
    cfg = config(w)
    confirm(w)
    inputs = c.d.inputs()[512:]
    if len(inputs) != n.N:
        raise ValueError("Different histories")
    ref = independent(w, inputs)
    print("Verified independent reference load", w, flush=True)
    paths = a.files(w, FILES[0])
    extra = tuple(a.files(w, m)[1] for m in FILES[1:])
    tmp, seconds = n.native.execute(
        w,
        paths,
        inputs + [inputs[i] for i in n.SAMPLE],
        tap.exe(e.WIDE),
        dest,
        extra=extra,
    )
    rows = observed(tmp)
    result = {
        "hash": checksum(tmp),
        "seconds": seconds,
        "rows": rows,
        "summary": summary(rows),
        "reload": ref,
    }
    confirm(w)
    tmp.replace(dest.with_suffix(".bin"))
    c.save(dest, cfg, result, lambda f: checked(w, f, True))
    print(
        "Verified compact interventions", w, result["summary"]["relative"], flush=True
    )


def jobs():
    from campaign import Work

    yield a.job()
    for w in a.WIDTHS:
        yield Work(
            "channel-patch-" + w,
            marker(w),
            (*c.d.job().command[:-2], SCRIPT.name, w),
            (a.DONE, tap.BUILT, n.p.BUILD),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
