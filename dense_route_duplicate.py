"""Cross the displayed lookup count with the redundant factual action."""

import asyncio
import sys
from pathlib import Path

import dense_joint_trial as t
import dense_route_audit as audit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

j, g = t.j, audit.g
e, search = g.e, t.s.t.search
SCRIPT = Path(__file__)
ROOT = j.ROOT / "duplicate"
TEACHER = g.marker("teacher", "deliberating")
CONDITIONS = {
    "both": (True, 0),
    "web": (False, 1),
    "zero": (False, 0),
    "one": (True, 1),
}
ORDER = (*CONDITIONS, "again")
LIMIT = e.pr.MODES["direct"]


def marker(w):
    return ROOT / (j.key(w, j.JOINT) + ".json")


def prompt(q, cat, dup, count):
    history = [("facts", q["name"])] if dup else []
    history.append(("web", q["month"]))
    system, text = g.render(q, history, cat)
    old = f"Lookups remaining: {2 - len(history)}. Next action?"
    if count not in (0, 1) or not text.endswith(old):
        raise ValueError("Unexpected prompt")
    return system, text[: -len(old)] + f"Lookups remaining: {count}. Next action?"


def inputs(w):
    t.tool_checked(w, j.JOINT)
    path = t.tool_marker(w, j.JOINT)
    cat = read(g.h.x.h.SNAPSHOT)
    _, teacher = g.checked_run("teacher", "deliberating")
    qs, old = [], []
    for q, a, b in zip(
        g.panel(), teacher["rows"], read(path)["data"]["second"]["rows"], strict=True
    ):
        if q["condition"] != "mismatch":
            continue
        if (
            a["uid"] != q["uid"]
            or b["uid"] != q["uid"]
            or a["actions"][0][:2] != ["web", q["month"]]
            or b["actions"][0][:2] != ["facts", q["name"]]
            or not e.score(q, a["actions"], cat, 768, g.book)["minimal"]
        ):
            raise ValueError("Changed first actions")
        qs.append(q)
        old.append(b["actions"])
    if len(qs) != 24 or len({(q["name"], q["above"]) for q in qs}) != 24:
        raise ValueError("Unpaired probes")
    prompts = {k: [prompt(q, cat, *z) for q in qs] for k, z in CONDITIONS.items()}
    if len({p for group in prompts.values() for p in group}) != 96:
        raise ValueError("Repeated inputs")
    cfg = {
        "original": t.tool_config(w, j.JOINT),
        "earlier": read(path)["digest"],
        "teacher": read(TEACHER)["digest"],
        "driver": checksum(SCRIPT),
        "cases": digest([qs, cat, prompts]),
        "budget": LIMIT,
        "order": list(ORDER),
    }
    return cfg, prompts, qs, cat, old


def classify(q, action, cat):
    kind, key, length = action
    if (
        kind not in ("answer", "invalid", "cutoff", "facts", "web")
        or not 0 <= length <= LIMIT
    ):
        raise ValueError("Bad reply")
    extra = kind in ("facts", "web")
    if kind != "answer":
        return extra, False, False, False, False
    verdict, card, number = key.split()
    cites = card == q["card"] and float(number) == cat[q["month"]]["magnitude"]
    good = verdict == e.target(q, cat)
    if e.score(q, [["web", q["month"], 0], action], cat, LIMIT, g.book)["minimal"] != (
        cites and good
    ):
        raise ValueError("Scoring disagreement")
    return False, True, cites, good, cites and good


def summarize(qs, cat, old, data):
    rows = data["replies"]
    if (
        set(rows) != set(ORDER)
        or rows["both"] != rows["again"]
        or not 0 < data["seconds"] < 3600
        or not 0 < sum(data["buffers"].values()) < 1e6
    ):
        raise ValueError("Invalid control or cost")
    previous = set()
    reached = set()
    different = set()
    for i, (q, acts, y) in enumerate(zip(qs, old, rows["both"], strict=True)):
        if e.score(q, acts, cat, LIMIT, g.book)["correct"]:
            previous.add(i)
        if len(acts) == 3 and acts[1][:2] == ["web", q["month"]]:
            reached.add(i)
            if acts[2] != y:
                different.add(i)
    if previous - reached:
        raise ValueError("Missing evidence for baseline")
    scores, hits = {}, {}
    for arm in CONDITIONS:
        values = [classify(q, act, cat) for q, act in zip(qs, rows[arm], strict=True)]
        right = {i for i, v in enumerate(values) if v[-1]}
        pairs = {q["name"] for i, q in enumerate(qs) if i in right and q["above"]} & {
            q["name"] for i, q in enumerate(qs) if i in right and not q["above"]
        }
        hits[arm] = right
        scores[arm] = [
            *map(sum, zip(*values, strict=True)),
            len(pairs),
            len(right - previous),
            len(previous - right),
        ]
    return [len(reached), len(different), len(previous)], scores, hits


def checked(w, file=None):
    cfg, _, qs, cat, old = inputs(w)
    data = j.c.load(file or marker(w), cfg)
    return summarize(qs, cat, old, data), data


def verify_files(w, cfg):
    files = j.files(w, j.JOINT)
    if [checksum(x) for x in files] != [cfg[k] for k in ("model", "adapter")]:
        raise ValueError("Changed model")
    return files


def run(w):
    out = marker(w)
    if out.exists():
        return checked(w)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, prompts, qs, cat, old = inputs(w)
    model, edit = verify_files(w, cfg["original"])
    # The existing verifier checks both sources for every exhibit through MCP.
    asyncio.run(g.evaluate(None, "direct"))
    slots = cfg["original"]["batch"]
    log = out.with_suffix(".log")
    with (
        log.open("w") as stream,
        e.server(
            model,
            str(search.c.m.runtime.SERVER),
            slots=slots,
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=edit,
        ) as client,
    ):
        e.pr.check_template(client)
        search.criterion.verify_adapter(client, edit)
        student = e.Student(client, "direct", slots)
        replies = {}
        for k in ORDER:
            group = prompts["both" if k == "again" else k]
            replies[k] = [
                [*e.parse(text, done, g.book), n]
                for text, n, done in student.generate(group, LIMIT)
            ]
    data = {
        "replies": replies,
        "seconds": sum(x[-1] for x in student.engine.calls),
        "buffers": search.criterion.t.budgets(
            log.read_text(errors="replace"), w, adapter=True
        ),
    }
    verify_files(w, cfg["original"])
    result = summarize(qs, cat, old, data)
    j.c.save(out, cfg, data, lambda z: checked(w, z))
    print("Verified supplied histories", w, result[:2], flush=True)


def jobs():
    from campaign import Work

    for w in j.WIDTHS:
        yield Work(
            "route-duplicate-" + w,
            marker(w),
            (*j.c.d.job().command[:-2], SCRIPT.name, w),
            (j.DONE, TEACHER, t.tool_marker(w, j.JOINT)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
