"""Autonomous, hook-free reloads of partial-problem fits on two request orders."""

import random
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import dense_partial_fit as z
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t = z.t
p, b, live = t.p, t.b, t.live
ROOT = t.ROOT / "native"


class Prompt(NamedTuple):
    uid: str
    domain: str
    prompt: str
    answer: str


def prompt(q):
    # Pair the two different endings for each prefix, or both negations.
    parts = (q.prefix,) if q.split == "negation" else (q.prefix, q.suffix)
    return Prompt("-".join((q.split, q.group, *parts)), q.split, q.prompt, q.answer)


def marker(arm):
    z.adapter(arm)
    return ROOT / (arm + ".json")


def inputs(panel):
    qs, rows, _ = panel
    questions = list(map(prompt, qs))
    tokens = {(q.system, q.prompt): r[0] for q, r in zip(qs, rows, strict=True)}
    ids = {(q.system, q.prompt): j for j, q in enumerate(qs)}
    if len(tokens) != 224 or len({q.uid for q in questions}) != 224:
        raise ValueError("Overlapping prompts")
    keys = sorted(tokens)
    encoded = digest((keys, [tokens[key] for key in keys]))
    return questions, tokens, ids, encoded


def setup(arm, panel):
    questions, tokens, ids, encoded = inputs(panel)
    reg = panel[2]["data"]
    models = reg["student"].copy()
    source = None
    if arm != z.START:
        fitted = z.fitted()
        models["adapter"] = fitted["files"][arm]["adapter"]
        source = read(z.READY)["digest"]
    paths = t.b.t.a.p.paths(t.K)[0], z.adapter(arm)
    cfg = {
        "runner": p.runtime(),
        "native": p.built(),
        "registration": panel[2]["digest"],
        "driver": checksum(Path(__file__)),
        "fit": source,
        "bytes": sum(x.stat().st_size for x in paths),
        **models,
    }
    if (
        cfg["native"] != reg["native"]
        or reg["budget"] != live.BUDGET
        or live.pr.CONTEXT != 1536
    ):
        raise ValueError("Unmatched native engine")
    views = {}
    for mode in p.ORDERS:
        cases = questions.copy()
        if mode == b.CHANGED:
            random.Random(474592).shuffle(cases)
        plan = {
            **cfg,
            "mode": "reserve",
            "role": "partial-" + arm + "-" + mode,
            "batch": live.BATCH,
            "budget": live.BUDGET,
            "controller": [live.reserve.CAP, live.reserve.END, live.reserve.LIMIT],
            "cases": digest(cases),
            "layouts": digest((live.GAME, [])),
            "inputs": encoded,
        }
        data = cases, [], tokens
        live.verify_panel_inputs(plan, data)
        views[mode] = plan, data
    return {**cfg, "plans": {k: v[0] for k, v in views.items()}}, views, ids, paths


def verify(layout):
    cfg, _, _, paths = layout
    if (
        [checksum(z) for z in paths] != [cfg["model"], cfg["adapter"]]
        or p.runtime() != cfg["runner"]
        or p.built() != cfg["native"]
        or checksum(Path(__file__)) != cfg["driver"]
    ):
        raise ValueError("Deployment drift")


def check_orders(data, views):
    if set(data) != set(p.ORDERS):
        raise ValueError("Missing order")
    records = {}
    for mode, (plan, (cases, games, _)) in views.items():
        doc = data[mode]
        hits, _, groups = live.check_panel(doc, plan, cases, games)
        if {k: 2 * len(g) for k, g in groups.items()} != t.gen.SPLITS:
            raise ValueError("Invalid grouping")
        calls = [u for _, batch in doc["calls"] for u in batch]
        records[mode] = {
            case.uid: (r, c, hits[case.uid])
            for case, r, c in zip(cases, doc["rows"], calls, strict=True)
        }
    initial = views[b.FIRST][1][0]
    diffs = data[b.CHANGED]["divergence"]
    kept = []
    for q, i in zip(initial, diffs, strict=True):
        a, c = (records[m][q.uid] for m in p.ORDERS)
        if (
            type(i) != int
            or not 0 <= i <= max(a[0]["length"], c[0]["length"])
            or (i == 0 and a != c)
        ):
            raise ValueError("Invalid trajectory comparison")
        kept.append(bool(a[2] and c[2]))
    return kept


def checked(arm, panel=None):
    layout = setup(arm, panel or t.study())
    verify(layout)
    cfg, views, *_ = layout
    data = t.c.load(marker(arm), cfg)
    return cfg, check_orders(data, views), data


def run(arm):
    dest = marker(arm)
    panel = t.study()
    if dest.exists():
        return checked(arm, panel)
    layout = setup(arm, panel)
    verify(layout)
    cfg, views, ids, paths = layout
    ROOT.mkdir(parents=True, exist_ok=True)
    log = dest.with_suffix(".log")
    data = {}
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(p.EXE), *map(str, paths)],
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
                data[mode] = p.collect(proc, ids, mode, *views[mode])
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Missing comparisons")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Changed placement")
    for doc in data.values():
        doc["buffers"] = p.budgets(text, arm, adapter=True)
        doc["checksum"] = digest(doc)
    verify(layout)
    t.c.save(dest, cfg, data, lambda file: check_orders(t.c.load(file, cfg), views))
    print(
        "Verified unpatched",
        arm,
        "changed paths",
        sum(bool(v) for v in data[b.CHANGED]["divergence"]),
        flush=True,
    )


def jobs():
    from campaign import Work

    base = (*t.c.d.job().command[:-2], "dense_partial_trial.py")
    for arm in z.ARMS:
        if (
            arm == z.ORACLE
            and z.READY.is_file()
            and arm not in read(z.READY)["data"]["files"]
        ):
            continue
        deps = (
            (t.TEACHER, t.INPUTS, p.READY)
            if arm == z.START
            else (z.READY, marker(z.START))
        )
        yield Work("partial-native-" + arm, marker(arm), (*base, arm), deps)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
