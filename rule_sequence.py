"""Compare conditional responses to complete, verified trajectories under causal cuts."""

import json
import math
import subprocess
from pathlib import Path
from statistics import mean

import rule_sequence_inputs as inputs
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

j = inputs.spans.j
ROOT = inputs.ROOT
SCAN = ROOT / "pairs.json"
EXE = ROOT / "measure"
METHODS = ("sparse", "dense", "regret")
PAIRS = tuple(
    sorted(
        tuple(sorted((i, k)))
        for i in j.BLOCKS
        if i in j.f.WIDE
        for k in j.BLOCKS
        if k not in j.f.WIDE
    )
)
assert len(PAIRS) == len(set(PAIRS)) == 88


def job():
    from campaign import Work

    return Work(
        "rule-sequence-pairs",
        SCAN,
        (*j.job().command[:-1], "rule_sequence.py"),
        (inputs.DONE,),
    )


def sources():
    head, body, probe = j.sources()
    hook = probe[: probe.index('#include "network_body.h"')]
    body = (
        body[: body.index("    Floats forward(")]
        + "};\n"
        + body[body.index("static int top") : body.index("static void emit")]
    )
    for old, new in (
        (
            "bool parent, bool cpu) {",
            "int drop, bool native_) : native(native_) {\n        const bool cpu=false;",
        ),
        ("    Tap tap{};", "    Tap tap{}; bool native;"),
        ('tap.name=parent ? "l_out-15" : "l_out-5";', ""),
        (
            "(parent ? 3244981248ULL : 1623297024ULL)",
            "(3244981248ULL-drop*109320192ULL)",
        ),
        ("(parent ? 26 : 16)", "(26-drop)"),
        ("cp.cb_eval=hook;", "cp.cb_eval=native?nullptr:hook;"),
        ("cp.cb_eval_user_data=&tap;", "cp.cb_eval_user_data=native?nullptr:&tap;"),
    ):
        if body.count(old) != 1:
            raise ValueError("Changed inference wrapper")
        body = body.replace(old, new)
    return {
        "network_head.h": head,
        "bypass.h": hook + body,
        "sequence.cpp": Path("rule_sequence.cpp").read_text(),
    }


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, value in sources().items():
        (ROOT / name).write_text(value)
    j.g.t.r.test.t.build(ROOT / "sequence.cpp", EXE)


def config():
    ctrl, _, parent = j.config()
    panels = inputs.checked()
    return (
        {
            "version": 1,
            "source": ctrl["source"],
            "inputs": digest(panels),
            "panel": digest(ctrl),
            "code": digest(sources()),
            "pairs": digest(PAIRS),
            "methods": list(METHODS),
        },
        panels,
        parent,
    )


def payload(rows):
    return (
        str(len(rows))
        + "\n"
        + "".join(
            " ".join(map(str, (len(p), len(t), *p, *t))) + "\n" for _, p, t in rows
        )
    )


def validate(rows, values, source=False):
    for (_, _, target), points in zip(rows, values, strict=True):
        if len(target) != len(points) or any(
            type(tok) is not int
            or not 0 <= tok < 131072
            or not 0 <= kl < math.inf
            or not 0 <= loss < math.inf
            or (source and kl != 0)
            for tok, kl, loss in points
        ):
            raise ValueError("Invalid conditional scores")


def parse(fp, rows, source=False):
    result = []
    times = []
    for _, _, target in rows:
        fields = fp.readline().split()
        if len(fields) != 1 + 3 * len(target) or not 0 < float(fields[0]) < math.inf:
            raise ValueError("Missing prediction")
        times.append(float(fields[0]))
        result.append(
            [
                [int(fields[i]), float(fields[i + 1]), float(fields[i + 2])]
                for i in range(1, len(fields), 3)
            ]
        )
    validate(rows, result, source)
    return result, times


def run_probe(parent, panels, callback, native=False, *, root=ROOT, exe=EXE):
    mode = "native" if native else "scan"
    allrows = [x for group in panels for x in group]
    with (
        (root / (mode + ".log")).open("w") as log,
        subprocess.Popen(
            [exe, parent, mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        ) as proc,
    ):
        try:
            send, recv = proc.stdin, proc.stdout
            send.write(payload(allrows))
            send.flush()
            ref, times = parse(recv, allrows, True)
            if recv.readline().strip() != "READY":
                raise ValueError("Self comparison missing")

            def query(part, layout, path=None):
                if native != (path is not None):
                    raise ValueError("Invalid comparison mode")
                start = sum(len(x) for x in panels[:part])
                group = panels[part]
                request = f"{start} {len(group)} {j.mask(layout)}"
                print(
                    request + (" " + json.dumps(str(path)) if native else ""),
                    file=send,
                    flush=True,
                )
                output = parse(recv, group)
                if recv.readline().strip() != "DONE " + request:
                    raise ValueError("Changed measurement order")
                return output

            result = callback(ref, times, query)
            print("0 0 0", file=send, flush=True)
            send.close()
            if recv.readline().strip() != "RESTORED" or recv.read() or proc.wait():
                raise ValueError("Restoration failed")
            return result
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise


def scores(rows, ref, values):
    validate(rows, ref, True)
    validate(rows, values)
    costs = {k: [] for k in inputs.KINDS}
    for (kind, _, _), base, changed in zip(rows, ref, values, strict=True):
        distances = [-math.expm1(-v[1]) for v in changed]
        delta = [max(0.0, v[2] - r[2]) for r, v in zip(base, changed, strict=True)]
        sparse = mean(distances[i] for i in (0, (len(base) - 1) // 2, -1))
        costs[kind].append((sparse, mean(distances), (mean(delta) + max(delta)) / 2))
    if not all(costs.values()):
        raise ValueError("Missing skill")
    return {
        method: [mean(z[i] for z in points) for points in costs.values()]
        for i, method in enumerate(METHODS)
    }


def rank(measures, method):
    def key(layout):
        by_kind = measures[layout][method]
        return (
            max(by_kind) if method == "regret" else mean(by_kind),
            mean(by_kind),
            layout,
        )

    return sorted(measures, key=key)


def key_for(layout):
    return str(j.mask(layout))


def experiment(panels, reference, query):
    train, check = panels
    validate([*train, *check], reference, True)
    rows = [{}, {}]
    criteria = {}
    for pair in PAIRS:
        values = query(0, pair)
        rows[0][key_for(pair)] = values
        criteria[pair] = scores(train, reference[: len(train)], values)
    winners = {m: list(rank(criteria, m)[0]) for m in METHODS}
    # No check observations participate in candidate generation or selection.
    for pair in winners.values():
        key = key_for(pair)
        if key not in rows[1]:
            rows[1][key] = query(1, pair)
            validate(check, rows[1][key])
    return {"rows": rows, "winners": winners, "reference": reference}


def checked():
    doc = read(SCAN)
    cfg, panels, _ = config()
    data = doc["data"]
    if doc["config"] != cfg or digest(data) != doc["digest"]:
        raise ValueError("Changed scan")

    def replay(part, layout):
        return data["rows"][part][key_for(layout)]

    if data != experiment(panels, data["reference"], replay):
        raise ValueError("Changed winners")
    return data


def run():
    cfg, panels, parent = config()
    if checksum(parent) != cfg["source"]:
        raise ValueError("Different source")
    build()

    def select(ref, times, query):
        return experiment(panels, ref, lambda i, v: query(i, v)[0])

    data = run_probe(parent, panels, select)
    if cfg != config()[0] or checksum(parent) != cfg["source"]:
        raise ValueError("Changed calibration")
    write(SCAN, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified two-block cuts", checked()["winners"])


if __name__ == "__main__":
    run()
