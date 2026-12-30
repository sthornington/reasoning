"""Carry the frozen first choice across two physical width changes."""

import subprocess
import sys
from pathlib import Path

import dense_breadth as h
import dense_fresh_report as r
import dense_opening_trial as n
from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read

m, p, b = n.m, h.p, h.b
ROOT = m.ROOT / "narrow"
LAYOUTS = tuple(k for k in h.f.LAYOUTS if k != b.K)
ARMS = (m.FULL, m.OTHER, m.RESET)
TITLE = "### Can the same start recover decisions after narrowing?"


def marker(k, arm):
    if k not in LAYOUTS or arm not in ARMS:
        raise ValueError("Invalid narrow comparison")
    return ROOT / (k + "-" + arm + ".json")


def setup(k, arm, study):
    marker(k, arm)
    layout = h.ref.layout(k, b.DUAL, study)
    cfg, views, *_ = layout
    cfg.update(
        driver_open=checksum(Path(__file__)),
        collector=checksum(Path(h.__file__)),
        engine=n.built(),
        program=n.runtime(),
        selection=read(m.DONE)["digest"],
        opening=n.choice(arm),
        reference=read(h.ref.marker(k, b.DUAL))["digest"],
    )
    for mode, (plan, _, _) in views.items():
        plan.update(
            role=f"open-{k}-{arm}-{mode}", opening=cfg["opening"], engine=cfg["engine"]
        )
    if cfg["plans"] != {mode: plan for mode, (plan, _, _) in views.items()}:
        raise ValueError("Plan mismatch")
    if cfg["bytes"] >= read(h.ref.marker(b.K, b.DUAL))["config"]["bytes"]:
        raise ValueError("Not physically smaller")
    return layout


def verify(arm, layout):
    h.ref.verify(layout)
    cfg = layout[0]
    if (
        cfg["driver_open"] != checksum(Path(__file__))
        or cfg["collector"] != checksum(Path(h.__file__))
        or cfg["engine"] != n.built()
        or cfg["program"] != n.runtime()
        or cfg["opening"] != n.choice(arm)
    ):
        raise ValueError("Changed fixed opening")


def replay(before, after):
    return all(before[k] == after[k] for k in ("rows", "games")) and [
        v for _, group in before["calls"] for v in group
    ] == [v for _, group in after["calls"] for v in group]


def check(k, arm, path, layout):
    runs, docs = p.checked(b.DUAL, path, layout)
    if arm == m.RESET:
        initial = read(h.ref.marker(k, b.DUAL))["data"]
        if not all(replay(initial[mode], docs[mode]) for mode in p.ORDERS):
            raise ValueError("Narrow replay failed")
    return runs, docs


def checked(k, arm, study):
    layout = setup(k, arm, study)
    verify(arm, layout)
    return layout[0], *check(k, arm, marker(k, arm), layout)


def run(k, arm):
    path = marker(k, arm)
    study = h.f.dataset()
    if path.exists():
        return checked(k, arm, study)
    h.ref.checked(k, b.DUAL, study)
    layout = setup(k, arm, study)
    verify(arm, layout)
    cfg, views, ids, model, adapter = layout
    ROOT.mkdir(parents=True, exist_ok=True)
    log = path.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(n.EXE), str(model), str(adapter), str(cfg["opening"])],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            if proc.stdout.readline().strip() != "READY":
                raise ValueError("Startup")
            records = h.collect(proc, ids, views)
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Missing comparisons")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong placement")
    for doc in records.values():
        doc["buffers"] = p.budgets(text, b.DUAL, adapter=True)
        doc["checksum"] = digest(doc)
    verify(arm, layout)
    h.f.c.save(path, cfg, records, lambda f: check(k, arm, f, layout))
    print(
        "Verified narrowed opening",
        k,
        arm,
        "changed paths",
        sum(map(bool, records[b.CHANGED]["divergence"])),
        flush=True,
    )


def counts(gold, wide, original, current):
    missing = (gold & wide) - original
    return [
        len(gold),
        len(gold & current),
        len(missing),
        len(current & missing),
        len((gold & original) - current),
        len((gold & wide) - current),
        len((gold & current) - wide),
    ]


def report():
    if not m.DONE.exists():
        return []
    lines = [
        TITLE,
        "",
        "This [physical narrowing test](ACTIVATIONS.md#does-a-fixed-opening-also-help-after-physical-narrowing) transfers the two constant openings to earlier narrow Dual files. Each uses its existing adapter without deduction training. Both the teacher and original parent are unchanged. The panel is a development comparison.",
        "",
    ]
    if not any(marker(k, m.FULL).exists() for k in LAYOUTS):
        return lines + ["The two width comparisons are pending.", ""]
    study = h.f.dataset()
    qs = study[0][0]
    draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
    gold = r.earlier.split(h.f.teacher(study), draws)
    scores = {}
    decisions, cost = [], []
    for k in (b.K, *LAYOUTS):
        for arm in ("original", *ARMS):
            if arm == "original":
                cfg, runs, docs = h.ref.checked(k, b.DUAL, study)
            elif k != b.K and marker(k, arm).exists():
                cfg, runs, docs = checked(k, arm, study)
            else:
                continue
            a, z = p.ORDERS
            delta = r.parallel.compare(runs[a], runs[z], docs[z]["divergence"])
            scores[k, arm] = r.earlier.split(
                {key: v & runs[z][0][key] for key, v in runs[a][0].items()}, draws
            )
            for key in r.SKILLS:
                values = counts(
                    gold[key],
                    scores[b.K, "original"][key],
                    scores[k, "original"][key],
                    scores[k, arm][key],
                )
                decisions.append(row(k, arm, key, *values))
            params = (b.t.c.d.PARAMS if k == b.K else b.t.a.p.PARAMS) + b.t.t.fit.count(
                k
            )
            for order in p.ORDERS:
                cost.append(
                    row(
                        k,
                        arm,
                        order,
                        delta[0],
                        delta[-1],
                        f"{params:,}",
                        f"{cfg['bytes']:,}",
                        *r.parallel.cost(docs[order]),
                    )
                )
    return lines + [
        "Only repeated teacher successes count. Prior loss counts parent successes lost on narrowing. Restored counts those regained by the opening. Own loss is relative to the same file without an override. The final two columns compare with the wider parent.",
        "",
        "| File | Opening | Skill | Teacher | Kept | Prior loss | Restored | Own loss | Parent lost | Parent gained |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *decisions,
        "",
        "Changes count different trajectories and games after shuffling. Buffers include the cache and adapter. Each fixed policy also requires a single token index.",
        "",
        "| File | Opening | Order | Path changes | Game changes | Parameters | Bytes | MiB | Seconds | Tokens |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *cost,
        "",
    ]


def jobs():
    from campaign import Work

    cmd = (*h.f.c.d.job().command[:-2], "dense_opening_small.py")
    for arm in ARMS:
        for k in LAYOUTS:
            deps = (
                m.DONE,
                n.READY,
                n.marker(m.RESET),
                h.ref.marker(k, b.DUAL),
                h.f.TEACHER,
            )
            if arm == m.RESET:
                deps += (marker(k, m.FULL), marker(k, m.OTHER))
            yield Work(f"narrow-start-{k}-{arm}", marker(k, arm), (*cmd, k, arm), deps)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
