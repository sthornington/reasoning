"""Cross cache reuse and simultaneous requests during complete autonomous searches."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_source_report as source
import dense_trial as live
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s, f, t = source.s, source.f, source.previous.t
g = s.g
SCRIPT = Path(__file__)
ROOT = s.ROOT / "serving"
FILES = (f.ZERO, f.GUIDE, f.SAFE)
SERVED, COLD, ALONE, WARM = ("served", "cold", "alone", "warm")
SETTINGS = {SERVED: (12, True), COLD: (12, False), ALONE: (1, False), WARM: (1, True)}
PANELS = (("first", g.t.task), ("second", g))
VERIFY = ROOT / "token-identity.json"


def marker(mode, m):
    if mode not in SETTINGS or m not in FILES:
        raise ValueError("Unknown server test")
    return ROOT / (mode + "-" + m + ".json")


@cache
def original(m):
    _, doc = t.stage(t.TOOLS).t.tool_checked(m)
    cfg = doc["config"]
    expected = f.deployment(m)[1]
    if (
        (cfg["mode"], cfg["panel"], cfg["batch"], cfg["budget"])
        != ("direct", "direct", 12, 24)
        or any(cfg[k] != expected[k] for k in ("model", "adapter"))
        or cfg["runtime"] != live.search.c.m.runtime.checked()
    ):
        raise ValueError("Different deployment, server or token budget")
    return doc


@cache
def requests():
    cat = read(g.h.x.h.SNAPSHOT)
    out = []
    for label, bench in PANELS:
        for q in bench.panel():
            text = s.mac_core.render(*bench.render(q, [], cat))
            out.append((label, q["uid"], q["need"] != "read", text))
    if [x[-1] for x in out if x[2]] != [x[-1] for x in s.searches()]:
        raise ValueError("Different native opening requests")
    if len(out) != 240 or len({x[-1] for x in out}) != 240:
        raise ValueError("Missing or duplicate prompts")
    return out


def config(mode, m):
    marker(mode, m)
    doc = original(m)
    return {
        "mode": mode,
        "file": m,
        "driver": checksum(SCRIPT),
        "runtime": doc["config"]["runtime"],
        "files": f.deployment(m)[1],
        "collector": checksum(Path(live.search.__file__)),
        "client": checksum(Path(g.e.pr.__file__)),
        "endpoint": checksum(Path(s.mac_core.__file__)),
        "evidence": checksum(Path(g.e.__file__)),
        "renderer": [checksum(Path(p.__file__)) for _, p in PANELS],
        "requests": digest(requests()),
        "prior": doc["digest"],
        "cfg": digest(doc["config"]),
    }


def capture(engine, mode, records):
    size, reuse = SETTINGS[mode]
    complete = engine.complete

    def run(ids, budget):
        if budget != 24 or not 0 < len(ids) <= 12:
            raise ValueError("Different direct search batch")
        replies = []
        for start in range(0, len(ids), size):
            batch = ids[start : start + size]
            raw = complete(batch, budget, cache_prompt=reuse)
            for prompt, reply in zip(batch, raw, strict=True):
                times = reply["timings"]
                records.append(
                    [prompt, reply["tokens"][0], times["cache_n"], times["prompt_n"]]
                )
            replies.extend(raw)
        return replies

    engine.complete = run


def validate(mode, traces, data):
    reuse = SETTINGS[mode][1]
    seq, gold = [], iter(requests())
    if len(traces) != 2:
        raise ValueError("Missing trace")
    for (label, bench), trace in zip(PANELS, traces, strict=True):
        rows = data[label]["rows"]
        if len(trace) != sum(len(r["actions"]) for r in rows) or len(rows) != len(
            bench.panel()
        ):
            raise ValueError("Incomplete call history")
        for ids, token, cached, computed in trace:
            if (
                not all(type(i) is int and 0 <= i < 131072 for i in [*ids, token])
                or ids[:2] != [1, 17]
                or ids[-4:] != [34, 35, 6566, 1058]
                or type(cached) is not int
                or type(computed) is not int
                or not 0 <= cached < len(ids)
                or cached + computed != len(ids)
                or (not reuse and cached)
            ):
                raise ValueError("Unexpected tokens or reuse")
        for rec, (ids, token, cached, _) in zip(rows, trace[: len(rows)], strict=True):
            name, uid, search, _ = next(gold)
            if label != name or rec["uid"] != uid:
                raise ValueError("Changed evidence order")
            kind = rec["actions"][0][0]
            if kind in source.SOURCE and token != source.SOURCE[kind]:
                raise ValueError("First token differs from source action")
            if search:
                seq.append((ids, token, cached))
    if len(seq) != 192 or len({tuple(x[0]) for x in seq}) != 192:
        raise ValueError("Incomplete search replay")
    return seq


@cache
def reference_ids():
    return [x[0] for x in checked(SERVED, f.ZERO)[1]]


def checked(mode, m, file=None):
    doc = f.j.c.load(file or marker(mode, m), config(mode, m))
    data = doc["results"]
    cfg = original(m)["config"]
    scores = live.groups({"config": cfg, "data": data, "digest": digest(data)}, cfg)
    seq = validate(mode, doc["trace"], data)
    if (mode, m) != (SERVED, f.ZERO) and [x[0] for x in seq] != reference_ids():
        raise ValueError("Different prompt tokens")
    if mode == SERVED:
        for label, _ in PANELS:
            if data[label]["rows"] != original(m)["data"][label]["rows"]:
                raise ValueError("Original search trajectories changed")
    return scores, seq


def run(mode, m):
    path = marker(mode, m)
    if path.is_file():
        return checked(mode, m)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = config(mode, m)
    traced = []

    def student(client, name, slots):
        obj = g.e.Student(client, name, slots)
        traced.append([])
        capture(obj.engine, mode, traced[-1])
        return obj

    _, ref, files = f.deployment(m)
    verify = f.d.tr.r.t.a.verify
    verify(ref, files)
    old = original(m)["config"]
    results = live.search.collect(
        old["role"],
        old["panel"],
        files[0],
        old,
        files[1],
        path.with_suffix(".log"),
        student_factory=student,
    )
    verify(ref, files)
    f.j.c.save(
        path,
        cfg,
        {"trace": traced, "results": results},
        lambda file: checked(mode, m, file),
    )
    scores, seq = checked(mode, m)
    print(
        "Verified",
        mode,
        m,
        {k: len(v) for k, v in scores.items()},
        "reused",
        sum(x[-1] > 0 for x in seq),
        flush=True,
    )


def verification_config():
    return {
        "driver": checksum(SCRIPT),
        "ids": digest(reference_ids()),
        "native": s.config(s.SEARCH, f.GUIDE),
        "record": read(s.marker(s.SEARCH, f.GUIDE))["digest"],
    }


def identity(file=VERIFY):
    doc = f.j.c.load(file, verification_config())
    s.checked(s.SEARCH, f.GUIDE)
    expected = checksum(s.marker(s.SEARCH, f.GUIDE).with_suffix(".bin"))
    if (
        doc["sha"] != expected
        or checksum(VERIFY.with_suffix(".bin")) != expected
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Different scores on served IDs")
    return expected


def replay():
    if VERIFY.is_file():
        return identity()
    cfg = verification_config()
    seq = [
        s.row(s.SOURCES, ids, text)
        for ids, (_, _, text) in zip(reference_ids(), s.searches(), strict=True)
    ]
    width, ref, paths = f.deployment(f.ZERO)
    _, ref2, pair = f.deployment(f.GUIDE)
    verify = f.d.tr.r.t.a.verify
    verify(ref, paths)
    verify(ref2, pair)
    raw, secs = f.v.c.base.native.execute(
        width,
        paths,
        seq + [seq[i] for i in s.repeats(len(seq))],
        s.native.EXE,
        VERIFY,
        extra=(pair[1],),
    )
    verify(ref, paths)
    verify(ref2, pair)
    data = {"sha": checksum(raw), "seconds": secs}
    raw.replace(VERIFY.with_suffix(".bin"))
    f.j.c.save(VERIFY, cfg, data, identity)
    print("Verified tokenization and exact replay on", len(seq), "requests", flush=True)


def jobs():
    from campaign import Work

    cmd = (*f.j.c.d.job().command[:-2], SCRIPT.name)
    deps = [
        t.experiment().panel(t.TOOLS).marker(t.c.RESET, t.TOOLS),
        *(s.marker(s.SEARCH, k) for k in s.PAIRS),
    ]
    for mode in SETTINGS:
        for m in FILES:
            dest = marker(mode, m)
            yield Work(
                "serve-choice-" + mode + "-" + m, dest, (*cmd, mode, m), tuple(deps)
            )
            deps.append(dest)
        if mode == COLD:
            yield Work(
                "serve-choice-token-check",
                VERIFY,
                (*cmd, "verify"),
                (marker(SERVED, f.ZERO), s.native.BUILD, s.marker(s.SEARCH, f.GUIDE)),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["verify"]:
            replay()
        else:
            run(*sys.argv[1:])
