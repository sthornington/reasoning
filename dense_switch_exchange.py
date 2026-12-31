"""Exchange a single premise across matched questions at registered residual layers."""

import math
import sys
from pathlib import Path

import dense_switch_trace as r
from binding_portable import checksum
from width_study import read

s, c, t, j = r.s, r.c, r.t, r.j
base = c.base
SCRIPT = Path(__file__)
ROOT = s.ROOT / "exchange"
ORDER = (t.WIDE, c.BASE, "shared")
N = s.SIZES[s.TEST]
REPEATS = tuple(range(0, N, 48))


def marker(m):
    if m not in ORDER:
        raise ValueError("Unknown deployment")
    return ROOT / (m + ".json")


def partners(qs):
    by = {(q.group, q.code, q.direction, q.side): i for i, q in enumerate(qs)}
    if len(by) != len(qs):
        raise ValueError("Repeated prompt")
    out = []
    for q in qs:
        i = by.get((q.group, q.code, q.direction, 1 - q.side))
        if i is None or qs[i].kind != q.kind or qs[i].answer == q.answer:
            raise ValueError("No premise reversal")
        out.append(i)
    return out


def arrange(ids, pairs, repeats):
    if len(ids) != len(pairs):
        raise ValueError("Missing premise")
    out = []
    for i in (*range(len(pairs)), *repeats):
        u, v = ids[pairs[i]], ids[i]
        if len(u) != len(v) or u == v or u[0] != v[0] or u[-1] != v[-1]:
            raise ValueError("Cannot align token positions")
        out.extend([u, v])
    return out


def decode(raw, dim, pairs, repeats):
    rec = base.trace.REC
    unit = dim * 4 + rec.size
    stride = unit * len(base.ORDER)
    n = len(pairs)
    if len(raw) != stride * (n + len(repeats)):
        raise ValueError("Wrong trace length")
    view = memoryview(raw)
    results = []
    for i in range(n):
        chunk = view[i * stride : (i + 1) * stride]
        parts = {k: chunk[h * unit : (h + 1) * unit] for h, k in enumerate(base.ORDER)}
        if (
            parts["other"] != parts["self"]
            or parts["other"] != parts["rollback"]
            or any(parts["target"] != parts[f"{layer}-full"] for layer in base.LAYERS)
        ):
            raise ValueError("Failed full exchange or rollback")
        scores = {}
        for k, block in parts.items():
            z = rec.unpack(block[-rec.size :])
            if (
                not all(map(math.isfinite, z))
                or z[8] not in range(131072)
                or z[8] in base.trace.x.TARGETS[4:6]
                or max(z[:4] + z[6:8]) > z[9]
            ):
                raise ValueError("Invalid vocabulary record")
            scores[k] = list(z)
        results.append(scores)
    for i, prior in enumerate(repeats, n):
        if (
            view[i * stride : (i + 1) * stride]
            != view[prior * stride : (prior + 1) * stride]
        ):
            raise ValueError("Unstable repetition")
    if any(results[i]["target"] != results[p]["other"] for i, p in enumerate(pairs)):
        raise ValueError("Different scores on reverse direction")
    return results


def check_history(m, scores):
    if m == t.WIDE:
        return
    prior = r.checked(m, verify=True)["rows"][r.N :]
    if [v["other"] for v in scores] != prior:
        raise ValueError("Unmodified scores changed")
    if m != "shared":
        return
    r.checked(c.BASE, verify=True)
    size = base.DIMS[c.W] * 52 * 4
    skip = c.trace.stride(c.W) - size
    with (
        r.marker(c.BASE).with_suffix(".bin").open("rb") as a,
        r.marker(m).with_suffix(".bin").open("rb") as b,
    ):
        for _ in range(r.TOTAL + len(r.REPEATS)):
            x, y = a.read(size), b.read(size)
            if len(x) != size or x != y:
                raise ValueError("Earlier residuals changed")
            a.seek(skip, 1)
            b.seek(skip, 1)


def setup(m):
    w, ref, paths = t.deployment(m) if m == t.WIDE else r.deployment(m)
    cfg = {
        "script": checksum(SCRIPT),
        "label": m,
        "ref": ref,
        "prompts": read(r.origin.marker(t.WIDE))["digest"],
        "panel": read(s.SEAL)["digest"],
        "exe": base.built(),
        "states": None if m == t.WIDE else read(r.marker(m))["digest"],
    }
    return cfg, w, paths, partners(s.study()[s.TEST])


def checked(m, file=None, verify=False):
    dest = marker(m)
    cfg, w, _, pairs = setup(m)
    doc = j.c.load(file or dest, cfg)
    if not 0 < doc["seconds"] < 7200 or len(doc["scores"]) != N:
        raise ValueError("Missing exchange measurements")
    if verify:
        path = dest.with_suffix(".bin")
        if (
            checksum(path) != doc["hash"]
            or decode(path.read_bytes(), base.DIMS[w], pairs, REPEATS) != doc["scores"]
        ):
            raise ValueError("Changed exchange")
        check_history(m, doc["scores"])
    return doc


def run(m):
    dest = marker(m)
    if dest.is_file():
        return checked(m, verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, w, paths, pairs = setup(m)
    t.a.verify(cfg["ref"], paths)
    ids = arrange(r.origin.inputs()[s.TEST], pairs, REPEATS)
    tmp, sec = base.native.execute(w, paths, ids, base.exe(w), dest)
    scores = decode(tmp.read_bytes(), base.DIMS[w], pairs, REPEATS)
    t.a.verify(cfg["ref"], paths)
    path = dest.with_suffix(".bin")
    tmp.replace(path)
    data = {"seconds": sec, "scores": scores, "hash": checksum(path)}
    j.c.save(dest, cfg, data, lambda f: checked(m, f, True))
    print(
        "Verified directed premise exchanges", m, len(scores), round(sec, 2), flush=True
    )


def jobs():
    from campaign import Work

    for m in ORDER:
        deps = [base.BUILD, r.origin.marker(c.RESET), r.marker(c.BASE)]
        if m == "shared":
            deps.extend([r.marker(m), r.READY, r.marker(c.RESET)])
        yield Work(
            "forms-exchange-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
