"""One server, one adapter, two host capabilities and no task-dependent routing."""

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path

import contract_trial as policy
import dense_contrast_trial as active
import dense_isolated_trial as i
import dense_rollback as rollback
from binding_portable import checksum
from skills_probe import digest
from width_study import read

v, t, p, c, h, f = i.v, i.t, i.p, i.c, i.h, i.f
g = policy.g
ROOT = rollback.ROOT / "switch"
TOOLS = {
    "first": ("peak_event", "transfer_card"),
    "second": ("peak_event", "gate_card"),
}
ORDER = (p.BASE, *reversed(f.LAYOUTS))


def marker(k):
    if k not in ORDER:
        raise ValueError("Unknown model")
    return ROOT / (k + ".json")


def session(client, tools):
    offered = frozenset(tools)
    if offered and offered not in [frozenset(x) for x in TOOLS.values()]:
        raise ValueError("Unsupported tool contract")
    return policy.AdapterRequests(client, bool(offered))


def references(k):
    marker(k)
    if k == p.BASE:
        return c.BASE, c.TOOL, v.marker(p.BASE, v.TOOLS), rollback.DONE
    return (
        p.paths(k)[0],
        active.shared.adapter(k, active.shared.SHARED),
        active.transfer.marker(k, active.shared.SHARED, v.TOOLS),
        i.marker(k, i.REOPEN, v.THINK),
    )


def config(k, panel):
    _, _, tool_doc, original = references(k)
    if k == p.BASE:
        cfg = v.config(k, v.TOOLS)
        plan = v.config(k, v.THINK, panel)
    else:
        cfg = active.transfer.config(
            active.transfer.key(k, active.shared.SHARED), v.TOOLS
        )
        plan = i.config(i.key(k, i.BARE), v.THINK, panel)
        plan["adapter"] = cfg["adapter"]
    plan = {**plan, "role": "switch-" + k}
    if (
        any(plan[j] != cfg[j] for j in ("model", "adapter", "batch"))
        or plan["budget"] != 768
        or cfg["budget"] != 24
    ):
        raise ValueError("Changed budget, model or batch")
    return {
        "driver": checksum(Path(__file__)),
        "contract": checksum(Path(policy.__file__)),
        "reason": plan,
        "tools": cfg,
        "capabilities": {j: list(x) for j, x in TOOLS.items()},
        "prior": [checksum(tool_doc), checksum(original)],
    }


def catalogs(client):
    data = {}
    for label, bench in (("first", g.t.task), ("second", g)):
        routed = session(client, TOOLS[label])
        engine = g.e.Student(routed, "direct", slots=h.live.BATCH)
        rows = asyncio.run(bench.evaluate(engine, "direct"))
        data[label] = {
            "rows": rows,
            "seconds": sum(x[-1] for x in engine.engine.calls),
            "count": routed.count,
        }
    return data


def tool_doc(data, run, cfg):
    results = {"buffers": data["reason"]["buffers"]}
    for label in TOOLS:
        rec = data[run][label]
        if rec["count"] != sum(len(q["actions"]) for q in rec["rows"]):
            raise ValueError("Unconfirmed generation")
        results[label] = {"rows": rec["rows"], "seconds": rec["seconds"]}
    return {"data": results, "digest": digest(results), "config": cfg["tools"]}


def checked(k, file=None, panel=None):
    panel = panel or h.dataset()
    cfg = config(k, panel)
    data = c.load(file or marker(k), cfg)
    _, _, tools, reason = references(k)
    source = read(tools)
    t.groups(source, cfg["tools"])
    if k == p.BASE:
        rollback.checked(panel)
    else:
        i.checked(i.key(k, i.REOPEN), v.THINK, inputs=panel)
    doc = data["reason"]
    h.live.verify_panel_inputs(cfg["reason"], panel[0])
    qs, games, _ = panel[0]
    _, hits, groups = h.live.check_panel(doc, cfg["reason"], qs, games)
    n = sum(len(items) for _, items in doc["calls"])
    if not n <= data["plain"] <= 2 * n or set(groups) != set(h.repeat.DOMAINS):
        raise ValueError("Missing reasoning confirmations")
    matches = [t.replay(doc, "reserve") == t.replay(read(reason), "reserve")]
    out = {name: {z for z in ids if hits[z]} for name, ids in groups.items()}
    out["unaided"] = set.union(*(out[j] for j in h.UNAIDED))
    out["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    for run in ("before", "after"):
        event = tool_doc(data, run, cfg)
        scores = t.groups(event, cfg["tools"])
        out.update({run + " " + j: ids for j, ids in scores.items()})
        matches.append(t.replay(event, "direct") == t.replay(source, "direct"))
    return out, matches


def run(k):
    if marker(k).exists():
        return checked(k)
    ROOT.mkdir(exist_ok=True, parents=True)
    panel = h.dataset()
    cfg = config(k, panel)
    base, adapter, _, _ = references(k)
    result = {}

    @contextmanager
    def crossover(client):
        result["before"] = catalogs(client)
        plain = session(client, ())
        yield plain
        result["plain"] = plain.count
        result["after"] = catalogs(client)

    stage = marker(k).with_suffix(".stage.json")
    h.live.run_plan(
        stage,
        cfg["reason"],
        model_path=base,
        executable=t.search.c.m.runtime.SERVER,
        adapter=adapter,
        panel_inputs=panel[0],
        profile=crossover,
    )
    result["reason"] = read(stage)
    c.save(marker(k), cfg, result, lambda file: checked(k, file, panel))
    out, matches = checked(k, panel=panel)
    print(
        "Verified",
        k,
        "exact replays",
        matches,
        {j: len(ids) for j, ids in out.items()},
        flush=True,
    )


def job(k):
    from campaign import Work

    _, _, tools, plain = references(k)
    return Work(
        "same-session-" + k,
        marker(k),
        (*c.d.job().command[:-2], "dense_session_switch.py", k),
        (tools, plain),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
