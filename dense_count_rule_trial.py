"""Score independently executed, unassisted responses on count and polarity changes."""

import random
import subprocess
import sys
from pathlib import Path

import dense_count_rule as g
import dense_partial_fit as z
import dense_system as s
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p, b, t, live = g.p, g.t.b, g.t, g.live
ROOT = g.ROOT / "native"
LOCAL = s.LOCAL
ARMS = (z.START, LOCAL, *z.ARMS[1:])


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Wrong deployment")
    return ROOT / (arm + ".json")


def orders(panel):
    qs, ids, _ = panel
    encoded = {(live.DIRECT, q.prompt): x for q, x in zip(qs, ids, strict=True)}
    keys = live.pr.prompts(qs, [])
    mapping = {(live.DIRECT, q.prompt): i for i, q in enumerate(qs)}
    if len(keys) != 224 or set(encoded) != set(keys):
        raise ValueError("Unexpected prompts")
    shuffled = qs.copy()
    random.Random(9946732).shuffle(shuffled)
    return (
        {b.FIRST: qs, b.CHANGED: shuffled},
        encoded,
        mapping,
        digest((keys, [encoded[k] for k in keys])),
    )


def setup(arm, panel):
    marker(arm)
    prior = arm in (z.START, LOCAL)
    layout = s.LOCAL if arm == LOCAL else s.WIDE
    doc = panel[2]
    spec = doc["data"]["models"][layout].copy()
    actual, original = s.files(layout)
    if original != spec:
        raise ValueError("Different original")
    source = None
    if not prior:
        spec["adapter"] = z.fitted()["files"][arm]["adapter"]
        source = read(z.READY)["digest"]
        actual = actual[0], z.adapter(arm)
    cfg = {
        **spec,
        "driver": checksum(Path(__file__)),
        "teacher": read(g.TEACHER)["digest"],
        "inputs": read(g.INPUTS)["digest"],
        "source": source,
        "registration": doc["digest"],
        "build": p.built(),
        "runtime": p.runtime(),
        "bytes": sum(file.stat().st_size for file in actual),
    }
    if cfg["build"] != doc["data"]["native"] or live.BUDGET != doc["data"]["budget"]:
        raise ValueError("Changed inference")
    views, encoded, mapping, tokens = orders(panel)
    batch = {}
    for mode, questions in views.items():
        data = questions, [], encoded
        plan = {
            **spec,
            "mode": "reserve",
            "role": "count-" + arm + "-" + mode,
            "budget": live.BUDGET,
            "batch": live.BATCH,
            "controller": [live.reserve.CAP, live.reserve.END, live.reserve.LIMIT],
            "cases": digest(questions),
            "layouts": digest((live.GAME, [])),
            "inputs": tokens,
        }
        live.verify_panel_inputs(plan, data)
        batch[mode] = plan, data
    cfg["views"] = {m: item[0] for m, item in batch.items()}
    return cfg, batch, mapping, actual


def verify(layout):
    cfg, _, _, paths = layout
    if (
        [checksum(file) for file in paths] != [cfg["model"], cfg["adapter"]]
        or cfg["runtime"] != p.runtime()
        or cfg["build"] != p.built()
        or cfg["driver"] != checksum(Path(__file__))
    ):
        raise ValueError("Different files")


def compare(records, views):
    if set(records) != set(p.ORDERS):
        raise ValueError("Missing order")
    items = {}
    for mode, (plan, (qs, games, _)) in views.items():
        doc = records[mode]
        _, _, groups = live.check_panel(doc, plan, qs, games)
        if {k: len(v) for k, v in groups.items()} != dict.fromkeys(g.CLASSES, 56):
            raise ValueError("Wrong pairs")
        calls = [item for _, batch in doc["calls"] for item in batch]
        items[mode] = {
            q.uid: (r, c) for q, r, c in zip(qs, doc["rows"], calls, strict=True)
        }
    replies = []
    qs = views[b.FIRST][1][0]
    for q, n in zip(qs, records[b.CHANGED]["divergence"], strict=True):
        a, y = (items[k][q.uid] for k in p.ORDERS)
        if (
            type(n) != int
            or not 0 <= n <= max(a[0]["length"], y[0]["length"])
            or (not n and a != y)
        ):
            raise ValueError("Unexpected divergence")
        replies.append(
            a[0]["pred"].strip().casefold() if a == y and a[0]["done"] and not n else ""
        )
    return replies


def checked(arm, panel=None):
    layout = setup(arm, panel or g.study())
    verify(layout)
    cfg, views, *_ = layout
    data = g.c.load(marker(arm), cfg)
    return cfg, compare(data, views), data


def run(arm):
    dest = marker(arm)
    if dest.exists():
        return checked(arm)
    panel = g.study()
    g.teacher(panel)
    layout = setup(arm, panel)
    cfg, views, mapping, files = layout
    verify(layout)
    ROOT.mkdir(exist_ok=True, parents=True)
    log = dest.with_suffix(".log")
    records = {}
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(p.EXE), *map(str, files)],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            if proc.stdout.readline().strip() != "READY":
                raise ValueError("Startup failed")
            for mode in p.ORDERS:
                records[mode] = p.collect(proc, mapping, mode, *views[mode])
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Missing comparison")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Different placement")
    for doc in records.values():
        doc["buffers"] = p.budgets(text, arm, adapter=True)
        doc["checksum"] = digest(doc)
    verify(layout)
    g.c.save(dest, cfg, records, lambda file: compare(g.c.load(file, cfg), views))
    print(
        "Verified rule changes",
        arm,
        "unstable paths",
        sum(bool(x) for x in records[b.CHANGED]["divergence"]),
        flush=True,
    )


def jobs():
    from campaign import Work

    base = (*g.c.d.job().command[:-2], "dense_count_rule_trial.py")
    for arm in ARMS:
        if (
            arm == z.ORACLE
            and z.READY.exists()
            and arm not in read(z.READY)["data"]["files"]
        ):
            continue
        deps = () if arm in (z.START, LOCAL) else (z.READY, marker(z.START))
        yield Work(
            "count-rule-" + arm,
            marker(arm),
            (*base, arm),
            (g.TEACHER, g.INPUTS, p.READY, *deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
