"""Frozen opening choices transferred to a separate panel of truth-count quartets."""

import subprocess
import sys
from pathlib import Path

import dense_count_rule_report as report_rule
import dense_opening_trial as n
from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read

ref, g, m = report_rule.trial, report_rule.g, n.m
ARMS = (m.FULL, m.OTHER, m.RESET)
ROOT = m.ROOT / "rules"
TITLE = "### Does a constant opening transfer to new rules?"


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Invalid condition")
    return ROOT / (arm + ".json")


def layout(arm, panel):
    marker(arm)
    cfg, orders, ids, paths = ref.setup(n.z.SELF, panel)
    cfg.update(
        opening=n.choice(arm),
        selection=read(m.DONE)["digest"],
        comparison=read(ref.marker(n.z.SELF))["digest"],
        intervention=checksum(Path(__file__)),
        family=n.runtime(),
        runner=n.built(),
    )
    for mode, (plan, _) in orders.items():
        plan.update(
            role="rule-opening-" + arm + "-" + mode,
            opening=cfg["opening"],
            runner=cfg["runner"],
        )
    if cfg["views"] != {k: v[0] for k, v in orders.items()}:
        raise ValueError("Plans detached")
    return cfg, orders, ids, paths


def score(records, views, arm):
    answers = ref.compare(records, views)
    if arm == m.RESET:
        original = read(ref.marker(n.z.SELF))["data"]
        for order in n.p.ORDERS:
            if n.sequence(records[order]) != n.sequence(original[order]):
                raise ValueError("Rule responses changed on reset")
    return answers


def checked(arm, panel):
    setup = layout(arm, panel)
    ref.verify(setup)
    cfg, views, *_ = setup
    records = g.c.load(marker(arm), cfg)
    return cfg, score(records, views, arm), records


def run(arm):
    path = marker(arm)
    panel = g.study()
    if path.exists():
        return checked(arm, panel)
    g.teacher(panel)
    ref.checked(n.z.SELF, panel)
    setup = layout(arm, panel)
    ref.verify(setup)
    cfg, views, ids, paths = setup
    ROOT.mkdir(parents=True, exist_ok=True)
    log = path.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(n.EXE), *map(str, paths), str(cfg["opening"])],
            env=n.p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            records = n.shared.play(proc, views, ids)
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Placement drift")
    for item in records.values():
        item["buffers"] = n.p.budgets(text, n.z.SELF, adapter=True)
        item["checksum"] = digest(item)
    ref.verify(setup)
    if cfg["runner"] != n.built() or cfg["opening"] != n.choice(arm):
        raise ValueError("Changed controller")
    g.c.save(path, cfg, records, lambda dest: score(g.c.load(dest, cfg), views, arm))
    print(
        "Verified transfer",
        arm,
        "changed paths",
        sum(map(bool, records[ref.b.CHANGED]["divergence"])),
        flush=True,
    )


def overlap(teacher, original, now):
    kept = teacher & now
    return [
        len(now),
        len(teacher),
        len(kept),
        len(teacher - kept),
        len(kept - original),
        len((teacher & original) - now),
    ]


def report():
    if not m.DONE.exists():
        return []
    lines = [
        TITLE,
        "",
        "The [independent check](ACTIVATIONS.md#will-the-fixed-opening-help-when-the-rule-itself-changes) uses the same two opening tokens chosen on the earlier fitting prompts. Each is applied to Self for one step. No other weights are loaded. The primary comparison counts teacher successes on pairs where the required truth count changes. Each pair requires both answers.",
        "",
    ]
    if not marker(m.FULL).exists():
        return lines + ["The transfer test is pending.", ""]
    panel = g.study()
    teacher = report_rule.measure(panel[0], g.teacher(panel))[0]
    base = None
    summary, costs = [], []
    for arm in (n.z.SELF, *ARMS):
        if arm == n.z.SELF:
            cfg, answers, records = ref.checked(arm, panel)
        elif marker(arm).exists():
            cfg, answers, records = checked(arm, panel)
        else:
            continue
        values = report_rule.measure(panel[0], answers)[0]
        if base is None:
            base = values
        for key in ("count", "equivalent", "groups", "one", "three"):
            summary.append(
                row(arm, key, *overlap(teacher[key], base[key], values[key]))
            )
        changes = sum(map(bool, records[ref.b.CHANGED]["divergence"]))
        for mode in n.p.ORDERS:
            costs.append(
                row(
                    arm,
                    mode,
                    changes,
                    f"{cfg['bytes']:,}",
                    *report_rule.parallel.cost(records[mode]),
                )
            )
    return lines + [
        "Count and equivalent are pairs. Groups require all four answers. One and three are individual decisions. Each change is relative to Self without an override. Reset requires a repeat of both original final response logs.",
        "",
        "| Opening | Target | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *summary,
        "",
        "Each file uses the same 3,245,718,528 parameters. Path changes compare the two request orders.",
        "",
        "| Opening | Order | Path changes | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


def jobs():
    from campaign import Work

    cmd = (*g.c.d.job().command[:-2], "dense_opening_rule.py")
    for arm in ARMS:
        yield Work(
            "rule-opening-" + arm,
            marker(arm),
            (*cmd, arm),
            (g.TEACHER, g.INPUTS, n.READY, m.DONE, ref.marker(n.z.SELF), n.marker(arm)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
