"""Lock partner contrasts on the original panel and repeat across inputs and widths."""

import sys
from itertools import combinations
from statistics import mean

import rule_sequence as s
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = s.ROOT / "transfer"
CONDITIONS = {
    "wide-check": (False, 1),
    "narrow-select": (True, 0),
    "narrow-check": (True, 1),
}
GAPS = {"sparse": 0.02, "dense": 0.02, "regret": 0.25}


def marker(k):
    if k not in CONDITIONS:
        raise ValueError("Invalid split")
    return ROOT / k / "data.json"


def job(k):
    from campaign import Work

    return Work(
        "rule-sequence-" + k,
        marker(k),
        (*s.job().command[:-1], "rule_sequence_transfer.py", k),
        (s.SCAN, s.j.g.DONE),
    )


def sources(narrow):
    code = s.sources()
    if narrow:
        body = code["bypass.h"]
        for old, new in (
            ("3244981248ULL", "2386197504ULL"),
            ("109320192ULL", str(109320192 - 3 * (8448 - 4864) * 3072) + "ULL"),
        ):
            if body.count(old) != 1:
                raise ValueError("Unrecognized shape")
            body = body.replace(old, new)
        code["bypass.h"] = body
    return code


def config(k):
    narrow, i = CONDITIONS[k]
    cfg, panels, parent = s.config()
    if narrow:
        parent = s.j.g.t.r.model.path("project")
        model = read(s.j.g.DONE)["config"]["model"]
    else:
        model = cfg["source"]
    return (
        {
            "version": 1,
            "name": k,
            "parent": model,
            "inputs": digest(panels[i]),
            "program": digest(sources(narrow)),
            "control": digest(read(s.SCAN)),
            "gaps": GAPS,
        },
        panels[i],
        parent,
    )


def evaluate(panel, data):
    if set(data) != {"ref", "scores"} or set(data["scores"]) != {
        s.key_for(p) for p in s.PAIRS
    }:
        raise ValueError("Missing cuts")
    return {
        p: s.scores(panel, data["ref"], data["scores"][s.key_for(p)]) for p in s.PAIRS
    }


def check_replay(k, data, orig):
    if k == "wide-check" and (
        data["ref"] != orig["reference"][s.inputs.PER_SPLIT :]
        or any(data["scores"][key] != v for key, v in orig["rows"][1].items())
    ):
        raise ValueError("Changed repeated observations")


def checked(k):
    cfg, panel, _ = config(k)
    doc = read(marker(k))
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Altered panel")
    check_replay(k, doc["data"], read(s.SCAN)["data"])
    return evaluate(panel, doc["data"])


def primary(table, m):
    return {p: (max(v[m]) if m == "regret" else mean(v[m])) for p, v in table.items()}


def contrasts(costs, wide, gap):
    if gap <= 0 or set(costs) != set(s.PAIRS):
        raise ValueError("Need all candidate costs and a positive threshold")
    partners = [i for i in s.j.BLOCKS if (i in s.j.f.WIDE) != wide]
    targets = [i for i in s.j.BLOCKS if i not in partners]
    result = []
    for a, b in combinations(targets, 2):
        deltas = {i: difference(costs, a, b, i) for i in partners}
        lo = min(deltas, key=deltas.get)
        hi = max(deltas, key=deltas.get)
        if deltas[lo] <= -gap and deltas[hi] >= gap:
            result.append((a, b, lo, hi))
    return result


def difference(costs, a, b, other):
    return costs[tuple(sorted((a, other)))] - costs[tuple(sorted((b, other)))]


def transfer(target, locked, gap):
    signs = strong = 0
    for a, b, lo, hi in locked:
        x = difference(target, a, b, lo)
        y = difference(target, a, b, hi)
        signs += x < 0 < y
        strong += x <= -gap and y >= gap
    return len(locked), signs, strong


def report(table):
    rows = []
    for k in CONDITIONS:
        if not marker(k).exists():
            continue
        observed = checked(k)
        for m, gap in GAPS.items():
            source = primary(table, m)
            target = primary(observed, m)
            original = s.rank(table, m)[0]
            ranking = s.rank(observed, m)
            for wide in (True, False):
                locked = contrasts(source, wide, gap)
                rows.append(
                    row(
                        k,
                        m,
                        "Wide" if wide else "Regular",
                        *transfer(target, locked, gap),
                        ", ".join(map(str, original)),
                        ranking.index(original) + 1,
                        ", ".join(map(str, ranking[0])),
                    )
                )
    if not rows:
        return []
    return [
        "### Which block interactions repeated on the same two partners?",
        "",
        "The [replication](ACTIVATIONS.md#do-the-partner-reversals-predict-other-examples-or-a-narrower-student) locks both extreme partners for every large reversal on the wider student’s selection split. Sign requires both original orderings on exactly those partners. Large requires both gaps to clear the original thresholds. Wide-check changes topics and wording on the same student. Narrow-select changes the student to the related 2.39B model. Narrow-check changes both. The final columns report the rank of the original choice among all 88 removals under the same criterion.",
        "",
        "| Test | Rule | Class | Locked | Sign | Large | Original cut | New rank | New winner |",
        "|---|---|---|---:|---:|---:|---|---:|---|",
        *rows,
        "",
    ]


def run(k):
    cfg, panel, parent = config(k)
    src = marker(k).parent
    src.mkdir(parents=True, exist_ok=True)
    if checksum(parent) != cfg["parent"]:
        raise ValueError("Wrong student")
    for name, code in sources(CONDITIONS[k][0]).items():
        (src / name).write_text(code)
    exe = src / "probe"
    s.j.g.t.r.test.t.build(src / "sequence.cpp", exe)

    def compare(ref, times, query):
        return {"ref": ref, "scores": {s.key_for(p): query(0, p)[0] for p in s.PAIRS}}

    data = s.run_probe(parent, [panel], compare, root=src, exe=exe)
    check_replay(k, data, s.checked())
    evaluate(panel, data)
    if cfg != config(k)[0] or checksum(parent) != cfg["parent"]:
        raise ValueError("Changed input")
    write(marker(k), {"config": cfg, "digest": digest(data), "data": data})
    table = checked(k)
    print("Verified", k, {m: s.rank(table, m)[0] for m in s.METHODS})


if __name__ == "__main__":
    run(sys.argv[1])
