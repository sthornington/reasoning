"""Replay a student's own sensor searches and change only its last reply."""

import copy
import sys
import time

import rule_cold_room as c
import rule_cold_room_report as report
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

d, e, s = c.d, c.e, c.fork.s
ARMS = ("during", c.t.paired.ARMS[-1])
POLICIES = ("immediate", "reserve")


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Unknown sensor test")
    return d.ROOT / ("finish-" + arm + ".json")


def job(arm):
    from campaign import Work

    return Work(
        "cold-finish-" + arm,
        marker(arm),
        (*c.job(arm).command[:-2], "rule_cold_finish.py", arm),
        (c.marker(arm), c.marker(c.TEACHER)),
    )


def config(arm):
    marker(arm)
    return {
        **c.config(arm),
        "policies": list(POLICIES),
        "version_finish": 1,
        "parent": digest(read(c.marker(arm))),
        "schedule": [s.reserve.CAP, s.reserve.END, s.reserve.LIMIT],
    }


def searches(book, original):
    panel = {}
    for case, r in zip(d.cases(book), original["rows"], strict=True):
        if case.access == "search":
            if r["uid"] != case.uid:
                raise ValueError("Mismatched parent order")
            panel[case] = r
    return panel


def requests(book, panel):
    groups = {}
    for case, item in panel.items():
        acts = item["actions"]
        if len(acts) == 3:
            history = [a[:2] for a in acts[:2]]
            prompt = d.render(case, book[case.lot], history)
            groups.setdefault(prompt, []).append(case)
    return groups


def replay(book, panel, engine):
    groups = requests(book, panel)
    start = time.monotonic()
    replies = engine.generate(list(groups), s.reserve.BUDGET) if groups else []
    seconds = time.monotonic() - start
    rows = copy.deepcopy(panel)
    for cases, (text, n, done) in zip(groups.values(), replies, strict=True):
        action = [*d.parse(text, done), n]
        for case in cases:
            rows[case]["actions"][2] = action
    return {"seconds": seconds, "rows": list(rows.values())}


def validate(book, panel, run, policy):
    if policy not in POLICIES or not 0 <= run["seconds"] < 1e6:
        raise ValueError("Bad reply schedule")
    limit = s.reserve.BUDGET if policy == "reserve" else s.reserve.LIMIT
    seen = {}
    scores = {}
    for (case, old), new in zip(panel.items(), run["rows"], strict=True):
        if len(old["actions"]) != 3:
            if old != new:
                raise ValueError("Changed an early stop")
        elif (
            len(new["actions"]) != 3
            or new["actions"][:2] != old["actions"][:2]
            or old["sources"] != new["sources"]
        ):
            raise ValueError("Changed call or evidence")
        # Unchanged early stops use the original direct budget.
        scores[case] = c.grade(
            case,
            book[case.lot],
            new,
            limit if len(old["actions"]) == 3 else s.reserve.LIMIT,
            seen,
        )
    return scores


def checked(arm, path=None):
    doc = read(path or marker(arm))
    data = doc["data"]
    if (
        doc["config"] != config(arm)
        or doc["digest"] != digest(data)
        or set(data["runs"]) != set(POLICIES)
    ):
        raise ValueError("Changed sensor comparison")
    c.station.validate_buffers(data["buffers"])
    base, prior = c.checked(arm)
    book = d.load()
    panel = searches(book, prior["runs"]["direct"])
    scores = {"direct": {k: base["direct"][k] for k in panel}}
    runs = {"direct": {"rows": list(panel.values())}}
    for policy, run in data["runs"].items():
        scores[policy] = validate(book, panel, run, policy)
        runs[policy] = run
    return scores, runs


def run(arm):
    cfg = config(arm)
    c.verify(arm, cfg)
    book = d.load()
    panel = searches(book, c.checked(arm)[1]["runs"]["direct"])
    model, adapter = c.w.files(arm)
    dst = marker(arm)
    log = dst.with_suffix(".log")
    runs = {}
    with (
        log.open("w") as stream,
        e.server(
            model,
            str(c.t.c.m.runtime.SERVER),
            slots=cfg["batch"],
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        e.pr.check_template(client)
        c.t.live.criterion.verify_adapter(client, adapter)
        for policy in POLICIES:
            print("Sensor finish", arm, policy, len(requests(book, panel)), flush=True)
            engine = s.Student(client, s.MODE, cfg["batch"], policy=policy)
            runs[policy] = replay(book, panel, engine)
            validate(book, panel, runs[policy], policy)
    buffers = c.t.live.criterion.t.budgets(
        log.read_text(errors="replace"), arm, adapter=True
    )
    data = {"runs": runs, "buffers": buffers}
    c.verify(arm, cfg)
    tmp = dst.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    scores, _ = checked(arm, tmp)
    tmp.replace(dst)
    print(
        "Verified sensor searches",
        arm,
        {k: sum(x["strict"] for x in values.values()) for k, values in scores.items()},
    )


def results():
    present = [arm for arm in ARMS if marker(arm).is_file()]
    if not present:
        return []
    book = d.load()
    teacher = c.checked(c.TEACHER)[0]["deliberating"]
    target = report.summarize(teacher, book, "search")
    totals = []
    overlap = []
    for arm in present:
        scores, runs = checked(arm)
        prior = {}
        for mode in ("direct", *POLICIES):
            panel = scores[mode]
            cur = report.summarize(panel, book, "search")
            wins = cur["decisions"]
            tokens = sum(a[2] for r in runs[mode]["rows"] for a in r["actions"])
            totals.append(
                row(
                    arm,
                    mode,
                    sum(len(r["actions"]) == 3 for r in runs[mode]["rows"]),
                    sum(x["format"] for x in panel.values()),
                    len(wins),
                    len(wins & target["decisions"]),
                    len(target["decisions"] - wins),
                    len(cur["both"]),
                    len(cur["withdrawn"]),
                    sum(x["unsupported"] for x in panel.values()),
                    tokens,
                )
            )
            if mode == "reserve":
                for ref, old in prior.items():
                    overlap.append(
                        row(
                            arm,
                            ref,
                            *report.paired(cur["both"], old["both"], list(book)),
                        )
                    )
            prior[mode] = cur
    return [
        "### Does saving deliberation for the last reply help?",
        "",
        "The [timing test](ACTIVATIONS.md#does-deliberation-help-after-the-last-lookup) reuses each model's own two direct requests, including errors and early stops. Only searches that used both calls receive a new final prompt. Immediate closes the work field right away. Reserve allows up to 768 tokens with the same work instruction. Tokens include the two original calls when made. Kept and missed compare strict successes with the 120B deliberating teacher.",
        "",
        "| File | Final policy | Two calls /64 | Format | Solved | Kept | Missed | Both /16 | Withdrawn /16 | Unsupported | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "Each contrast counts correction pairs gained and lost by Reserve against the indicated control. Intervals resample the 16 lots jointly. The wider student motivated the schedule. Low tests it in a second file on the same lots.",
        "",
        "| File | Control | Gained | Lost | Difference in points | Lower | Upper |",
        "|---|---|---:|---:|---:|---:|---:|",
        *overlap,
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
