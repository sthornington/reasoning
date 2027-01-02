"""Screen same-layer FFN substitutions by replaying paired training activations."""

import math
import os
import random
import struct
import subprocess
from functools import cache
from pathlib import Path
from statistics import fmean

import dense_three_frozen_trial as frozen
import dense_three_operator_states as s
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = s.ROOT / "exchange"
READY = ROOT / "screen.json"
TRAIN = (0, 1, 4, 5)
CHECK = (12, 13, 16, 17)
SUBJECTS = TRAIN + CHECK
LARGE, SMALL = frozen.SOURCE, frozen.SMALL
HEADS = (frozen.BASE, frozen.FACTOR, frozen.TEACHER)
LABEL, BEST, RANDOM, WORST, RESET = ARMS = (
    "base",
    "selected",
    "matched",
    "adverse",
    "reset",
)
SEED = 871245
pack, body, STORE = s.export.pack, s.export.fit, s.panel.STORE


def shift(start, swaps):
    """Preserve the original per-layer group counts and all earlier removals."""
    result = [list(pair) for pair in start]
    used = set()
    for i, add, drop in swaps:
        if i in used or [i, add] not in start[80:] or [i, drop] in start:
            raise ValueError("Incompatible substitution")
        used.add(i)
        result[result.index([i, add])] = [i, drop]
    if len(start) != 106 or tuple(map(len, pack.layout(result))) != tuple(
        map(len, pack.layout(start))
    ):
        raise ValueError("Unmatched layer sizes")
    return result


def proposals(large, small, grams):
    if len(large) != 80 or small[:80] != large or len(small) != 106:
        raise ValueError("Missing nested controls")
    before, after = pack.layout(large), pack.layout(small)
    chosen = []
    for i, kept in enumerate(after):
        missing = set(before[i]) - set(kept)
        if not missing:
            continue

        def cost(ids, i=i):
            return fmean(sum(g[j][k] for j in ids for k in ids) for g in grams[i])

        candidates = [
            (cost((missing - {a}) | {b}), a, b) for a in sorted(missing) for b in kept
        ]
        v, a, b = min(candidates)
        if not math.isfinite(v) or v < 0:
            raise ValueError("Invalid history estimate")
        chosen.append([i, a, b])
    if len(chosen) != 9:
        raise ValueError("Changed number of intervened blocks")
    return chosen


@cache
def inputs():
    rows = s.inputs()[: s.N]
    qs = s.panel.examples()
    picked = []
    for u in SUBJECTS:
        group = [r for r in rows if qs[r[0]]["unit"] == u]
        if [(qs[i]["word"], qs[i]["side"]) for i, _, _ in group] != [
            (a, b) for a in range(8) for b in range(2)
        ]:
            raise ValueError("Unexpected comparison order")
        picked.extend(group)
    return picked


def spec():
    return {
        "script": checksum(SCRIPT),
        "native": s.native.built(),
        "capture": checksum(s.SCRIPT),
        "source": read(s.marker(LARGE))["digest"],
        "panel": read(s.panel.READY)["digest"],
        "model": read(s.export.READY)["digest"],
        "export": checksum(pack.SCRIPT),
        "layout": read(body.READY)["digest"],
        "train": read(body.plan.stats.READY)["digest"],
        "weights": read(frozen.old.fit.marker(LARGE))["digest"],
        "heads": [checksum(frozen.head(LARGE, k)) for k in HEADS],
        "rows": digest(inputs()),
    }


@cache
def design():
    plans = body.checked()
    small = plans[SMALL][0]
    return small, proposals(plans[LARGE][0], small, body.plan.stats.checked()["train"])


def score(raw, weights):
    x = []
    for p in range(5):
        row = struct.unpack_from("<2816f", raw, (12 * 5 + p) * s.W * 4)[5::16]
        norm = math.sqrt(sum(z * z for z in row))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("Empty state")
        x.append([z / norm for z in row])
    u = x[3] + x[4] + [(a + b + c) / 3 for a, b, c in zip(*x[:3], strict=True)]

    def dot(w):
        return w[-1] + sum(a * b for a, b in zip(w[:-1], u, strict=True))

    return [math.prod(dot(w) for w in group) for group in weights]


def projections():
    rows = []
    for k, n in zip(HEADS, (1, 2, 2), strict=True):
        raw = frozen.head(LARGE, k).read_bytes()
        rows.append(list(struct.iter_unpack("<529f", raw[-2116 * n :])))
    return rows


def reference():
    weights = projections()
    result = []
    with s.checked(LARGE).open("rb") as f:
        lookup = {i: k for k, (i, _, _) in enumerate(s.inputs()[: s.N])}
        for i, _, _ in inputs():
            f.seek(lookup[i] * s.ROW)
            result.append(score(f.read(s.ROW), weights))
    return result


def physical(selection, files):
    info = pack.build(selection, files)
    target = read(s.export.READY)["data"]["files"][SMALL]
    if any(info[k] != target[k] for k in ("bytes", "parameters")) or (
        selection == design()[0]
    ) != (info == target):
        raise ValueError("Wrong physical budget")
    return info


def replay(selection):
    weights = projections()
    rows = inputs()
    items = rows + [rows[0], rows[-1]]
    seq = (
        str(len(items))
        + "\n"
        + "".join(" ".join(map(str, [len(x), p, *x])) + "\n" for _, p, x in items)
    )
    lib = s.native.t.b.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "LD_LIBRARY_PATH": str(lib)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    with s.export.folder() as files:
        record = physical(selection, files)
        tmp = files[0].with_suffix(".states")
        subprocess.run(
            [s.native.EXE, *files, tmp],
            input=seq.encode(),
            env=env,
            check=True,
            stderr=subprocess.PIPE,
        )
        if tmp.stat().st_size != len(items) * s.ROW:
            raise ValueError("Incomplete replay")
        with tmp.open("rb") as f:
            outputs = []
            for j in range(len(rows)):
                raw = f.read(s.ROW)
                if j == 0:
                    first = raw
                outputs.append(score(raw, weights))
            if f.read(s.ROW) != first or f.read(s.ROW) != raw:
                raise ValueError("Prefix repeat changed")
        if [checksum(p) for p in files] != [record["model"], record["adapter"]]:
            raise ValueError("Body changed during replay")
        return [selection, record, outputs]


def metrics(ref, actual, start, k):
    if start not in (0, 64) or k not in range(3):
        raise ValueError("Unknown comparison split")
    a = [v[k] for v in ref[start : start + 64]]
    b = [v[k] for v in actual[start : start + 64]]
    if len(a) != 64 or len(b) != 64 or not all(math.isfinite(z) for z in (*a, *b)):
        raise ValueError("Invalid comparison split")
    diff = [x - y for x, y in zip(a, b, strict=True)]
    pairs = lambda z: {i for i in range(0, 64, 2) if z[i] > 0 > z[i + 1]}
    left, right = pairs(a), pairs(b)
    return [
        math.sqrt(
            fmean((x - y) ** 2 for x, y in zip(diff[::2], diff[1::2], strict=True))
        ),
        math.sqrt(fmean(x * x for x in diff)),
        len(left),
        len(right),
        len(left - right),
        len(right - left),
    ]


def plans(entries):
    baseline, options = design()
    ranked = sorted(
        options,
        key=lambda op: (
            metrics(entries["parent"], entries[str(op[0])][2], 0, 0)[0],
            op,
        ),
    )
    best = ranked[:2]
    groups = pack.layout(baseline)
    rng = random.Random(SEED)
    control = [[i, a, rng.choice([j for j in groups[i] if j != b])] for i, a, b in best]
    return {
        BEST: shift(baseline, best),
        RANDOM: shift(baseline, control),
        WORST: shift(baseline, ranked[-2:]),
        RESET: baseline,
    }


def validate(entries, complete):
    baseline, options = design()
    checks = {
        LABEL: baseline,
        **{str(i): shift(baseline, [[i, a, b]]) for i, a, b in options},
    }
    if "parent" not in entries or not set(entries) <= {"parent", *checks, *ARMS}:
        raise ValueError("Unexpected trial")
    if set(checks) <= entries.keys():
        checks.update(plans(entries))
    if not entries.keys() <= {"parent", *checks} or (
        complete and set(entries) != {"parent", *checks, *ARMS}
    ):
        raise ValueError("Missing trial")
    target = read(s.export.READY)["data"]["files"][SMALL]
    for result in [
        entries["parent"],
        *(v[2] for name, v in entries.items() if name != "parent"),
    ]:
        if len(result) != 128 or any(
            len(row) != 3 or not all(map(math.isfinite, row)) for row in result
        ):
            raise ValueError("Invalid replay")
    for name in entries.keys() - {"parent"}:
        sel, record, values = entries[name]
        if (
            sel != checks[name]
            or (name in (LABEL, RESET)) != (record == target)
            or any(record[k] != target[k] for k in ("bytes", "parameters"))
        ):
            raise ValueError("Incorrect weight edit")
        for start in (0, 64):
            for k in range(3):
                metrics(entries["parent"], values, start, k)
    if RESET in entries and entries[RESET] != entries[LABEL]:
        raise ValueError("Rollback changed activation")
    if complete and len({entries[a][1]["model"] for a in checks}) != len(checks) - 1:
        raise ValueError("Duplicate edits")
    return entries


def checked(file=READY):
    return validate(STORE.load(file, spec()), True)


def run():
    if READY.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    frozen.checked(LARGE)
    cfg = spec()
    temp = READY.with_suffix(".progress")

    def partial(p):
        return validate(STORE.load(p, cfg), False)

    data = partial(temp) if temp.exists() else {"parent": reference()}
    if data["parent"] != reference():
        raise ValueError("Changed source projections")

    def add(name, sel):
        if name in data:
            return
        data[name] = replay(sel)
        STORE.save(temp, cfg, data, partial)
        print(
            "Verified",
            name,
            "training",
            metrics(data["parent"], data[name][2], 0, 0),
            flush=True,
        )

    small, options = design()
    add(LABEL, small)
    for option in options:
        add(str(option[0]), shift(small, [option]))
    for key, sel in plans(data).items():
        add(key, sel)
    if cfg != spec():
        raise ValueError("Changed experiment")
    checked(temp)
    temp.replace(READY)
    print("Verified paired training interventions and full rollback", flush=True)


def job():
    from campaign import Work

    return Work(
        "ffn-exchange-screen",
        READY,
        ("flock", ".local/operator-depth.lock", "python3", "-B", "-u", SCRIPT.name),
        (s.marker(LARGE), frozen.old.fit.marker(LARGE), s.export.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
