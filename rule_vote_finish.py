"""Generate complete citations on the held crossover with the original instructions."""

import re
import sys
from decimal import Decimal
from time import monotonic

import rule_station as station
import rule_vote_gpu as probe
import rule_vote_rank as rank
import rule_vote_span as span
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

cross, v, r = probe.cross, probe.v, probe.r
e, t = station.e, station.t
ROOT = cross.ROOT / "finish"
TEACHER = "teacher"
MODES = ("direct", "deliberating")
STUDIES = {a: m for m in (rank, span) for a in (*m.ARMS, m.reset)}
RESETS = (rank.reset, span.reset)
ROLES = (TEACHER, *r.ARMS, *STUDIES)
BUDGET = {"direct": 24, "deliberating": 768}


def marker(arm, mode):
    if arm not in ROLES or mode not in MODES:
        raise ValueError("Unknown full response condition")
    return ROOT / f"{arm}-{mode}.json"


def jobs():
    from campaign import Work

    deps = (probe.marker("restore"),)
    for mode in MODES:
        if mode == "deliberating":
            yield Work(
                "vote-finish-teacher",
                marker(TEACHER, mode),
                (
                    ".local/research-tools/bin/python",
                    "-u",
                    "rule_vote_finish.py",
                    TEACHER,
                ),
                (*deps, *(marker(k, "direct") for k in r.ARMS)),
            )
        for k in r.ARMS:
            command = t.job(t.vote.PARENT, "direct").command[:-3]
            yield Work(
                "vote-finish-" + k + "-" + mode,
                marker(k, mode),
                (*command, "rule_vote_finish.py", k, mode),
                deps if mode == "direct" else (*deps, marker(TEACHER, mode)),
            )


def attention_jobs(study=rank):
    from campaign import Work

    command = t.job(rank.PARENT, "direct").command[:-3]
    for arm in (*study.ARMS, study.reset):
        deps = [rank.PASS if study == rank else study.DONE, marker("parent", "direct")]
        if arm == study.reset:
            deps.extend(marker(a, "direct") for a in study.ARMS)
        yield Work(
            "vote-check-" + arm,
            marker(arm, "direct"),
            (*command, "rule_vote_finish.py", arm, "direct"),
            tuple(deps),
        )


def cases():
    items = list(cross.prompts())
    cross.validate(items)
    data = []
    for _, _, _, _, p in items:
        question, tail = p["user"].split("\n", 1)
        name = question.split("station ", 1)[1].split(".", 1)[0]
        match = re.findall(
            r"^Station " + re.escape(name) + r"\. Card (\d{3})\.", tail, re.MULTILINE
        )
        value = re.findall(r"^Archive [^\n]+ (\d+\.\d)\.$", tail, re.MULTILINE)
        if len(match) != 1 or len(value) != 1:
            raise ValueError("Unbound card or measurement")
        data.append(((p["system"], p["user"]), (p["gold"], match[0], value[0])))
    if len(data) != 432 or len({x[0] for x in data}) != 432:
        raise ValueError("Duplicate requests")
    return data


def grade(reply, gold, limit):
    text, n, done = reply
    if (
        not isinstance(text, str)
        or type(done) != bool
        or type(n) != int
        or not 0 < n <= limit
    ):
        raise ValueError("Bad completion")
    parts = re.fullmatch(r"(YES|NO) ([0-9]{3}) ([0-9]+(?:\.[0-9]+)?)", text.strip())
    if not done:
        return "cutoff"
    if not parts:
        return "format"
    sign, card, val = parts.groups()
    if sign != gold[0]:
        return "decision"
    if card != gold[1] or Decimal(val) != Decimal(gold[2]):
        return "citation"
    return "correct"


def summary(data, mode):
    labels = [
        grade(x, gold, BUDGET[mode])
        for x, (_, gold) in zip(data["replies"], cases(), strict=True)
    ]
    right = {k for k, x in enumerate(labels) if x == "correct"}
    sets = {"Replies": right}
    for i, subject in enumerate(("Wave", "Quake")):
        for op, choices in [
            ("Below", (0, 1)),
            ("Less than", (0, 2)),
            ("Nine", (0, 1, 2)),
        ]:
            sets[subject + " " + op] = {
                j
                for j in range(24)
                if all(
                    j * 18 + i * 9 + 3 * d + q in right
                    for d in range(3)
                    for q in choices
                )
            }
    return sets, labels


def config(arm, mode):
    marker(arm, mode)
    if BUDGET != e.pr.MODES:
        raise ValueError("Changed budgets")
    cfg = {
        "version": 1,
        "cases": digest(cases()),
        "tokens": digest(cross.inputs()),
        "arm": arm,
        "mode": mode,
        "limit": BUDGET[mode],
    }
    if cfg["tokens"] != cross.PIN:
        raise ValueError("Wrong prompts")
    if arm == TEACHER:
        return {**cfg, "model": e.rev.fingerprint(TEACHER), "batch": 24}
    variant = arm in STUDIES
    ref = read(probe.marker("parent" if variant else arm))["config"]
    if variant and arm not in RESETS:
        fit = STUDIES[arm].records()["files"][arm]
        if fit["model"] != ref["model"]:
            raise ValueError("Wrong base")
        ref = {**ref, "adapter": fit["sha256"]}
    return {
        **cfg,
        "model": ref["model"],
        "adapter": ref["adapter"],
        "batch": e.pr.BATCH,
        "runtime": t.c.m.runtime.checked(),
        "advice": digest(e.guidance() if mode == "deliberating" else ""),
    }


def checked(arm, mode, path=None):
    doc = read(path or marker(arm, mode))
    data = doc["data"]
    if (
        doc["config"] != config(arm, mode)
        or digest(data) != doc["digest"]
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Changed participant")
    if arm != TEACHER:
        station.validate_buffers(data["buffers"])
    if arm in RESETS and data["replies"] != checked("parent", mode)[1]["replies"]:
        raise ValueError("Changed original replies")
    return summary(data, mode), data


def collect(engine, cfg, samples=None):
    prompts = [p for p, _ in (cases() if samples is None else samples)]
    start = monotonic()
    answers = []
    batch = cfg["batch"]
    for i in range(0, len(prompts), batch):
        part = prompts[i : i + batch]
        a = engine.generate(part, cfg["limit"])
        if len(a) != len(part):
            raise ValueError("Missing answer")
        answers.extend(list(reply) for reply in a)
        print(cfg["arm"], cfg["mode"], len(answers), flush=True)
    return {"seconds": monotonic() - start, "replies": answers}


def save(cfg, data):
    arm, mode = cfg["arm"], cfg["mode"]
    dst = marker(arm, mode)
    tmp = dst.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    (results, _), _ = checked(arm, mode, tmp)
    tmp.replace(dst)
    print(
        "Full decision", arm, mode, {k: len(s) for k, s in results.items()}, flush=True
    )


async def teacher(engine, role, cfg):
    if role != TEACHER:
        raise ValueError("Teacher required")
    for mode in MODES:
        if marker(role, mode).is_file():
            checked(role, mode)
        else:
            save(cfg[mode], collect(engine, cfg[mode]))


def run(arm, mode=None):
    probe.checked("restore")
    ROOT.mkdir(parents=True, exist_ok=True)
    if arm == TEACHER:
        from tool_names import run_session

        run_session(
            TEACHER,
            {m: config(TEACHER, m) for m in MODES},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
        for m in MODES:
            checked(arm, m)
        return
    cfg = config(arm, mode)
    save(cfg, student(cfg, marker(arm, mode), cases()))


def student(cfg, dest, samples, files=None):
    arm, mode = cfg["arm"], cfg["mode"]
    if files is not None:
        model, adapter = files
    elif arm in STUDIES and arm not in RESETS:
        model, adapter = STUDIES[arm].model(arm), STUDIES[arm].path(arm)
    else:
        model, adapter = probe.model("parent" if arm in RESETS else arm), v.ADAPTER

    def verify():
        if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Changed file")

    verify()
    log = dest.with_suffix(".log")
    with (
        log.open("w") as stream,
        e.server(
            model,
            str(t.c.m.runtime.SERVER),
            slots=cfg["batch"],
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        e.pr.check_template(client)
        t.live.criterion.verify_adapter(client, adapter)
        data = collect(e.Student(client, mode, cfg["batch"]), cfg, samples)
    data["buffers"] = t.live.criterion.t.budgets(
        log.read_text(errors="replace"), arm, adapter=True
    )
    verify()
    return data


def retention(groups):
    if ("teacher", "deliberating") not in groups or ("parent", "direct") not in groups:
        return []
    goal = groups["teacher", "deliberating"][0][0]["Replies"]
    prior = groups["parent", "direct"][0][0]["Replies"]
    target = set(range(13, 432, 18))
    rows = []
    for (arm, mode), ((sets, labels), data) in groups.items():
        hits = sets["Replies"]
        rows.append(
            row(
                mode,
                arm,
                len(hits & goal),
                len(goal - hits),
                len(hits - prior),
                len(prior - hits),
                len(hits & target & set(range(216))),
                len(hits & target & set(range(216, 432))),
                len((prior - hits) - target),
            )
        )
    return [
        "### What did the short replies miss?",
        "",
        "The reference for kept and lost is the 120B teacher with 768 tokens. Gains and losses use the unedited 24-token student. The first twelve earthquake records supplied the training candidates. The last twelve were already included in the aggregate. The two target columns count complete answers for “below” at equality, where the student initially missed all 24. Other lost counts previously correct answers lost outside those 24. The student and teacher use their own deliberation formats. All models saw the same evidence.",
        "",
        "| Budget | File | Teacher kept | Teacher lost | Student gained | Student lost | First /12 | Last /12 | Other lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    all_groups = {}
    rows = []
    profiles = []
    for mode in MODES:
        ready = [a for a in ROLES if marker(a, mode).is_file()]
        if not ready:
            continue
        groups = {a: checked(a, mode) for a in ready}
        all_groups.update({(key, mode): value for key, value in groups.items()})
        for arm, ((sets, labels), data) in groups.items():
            profiles.append(
                row(
                    mode,
                    arm,
                    *(
                        labels.count(k)
                        for k in ("correct", "cutoff", "format", "decision", "citation")
                    ),
                    sum(v[1] for v in data["replies"]),
                    f"{data['seconds']:.2f}",
                )
            )
            for k, items in sets.items():

                def other(name, k=k, items=items, groups=groups):
                    if name not in groups:
                        return ["–"] * 2
                    old = groups[name][0][0][k]
                    return [len(old & items), len(old - items)]

                rows.append(
                    row(mode, arm, k, len(items), *other("parent"), *other(TEACHER))
                )
    if not rows:
        return []
    return [
        "### Does the comparison survive a complete answer?",
        "",
        "Use the same 432 supplied histories. Every answer needs the right decision, three-digit identifier and exact numeric measurement. Short answers have 24 tokens, deliberating answers 768. Cutoff and format failures are counted before verdicts. Citation counts an incorrect identifier or value after a correct verdict. Time covers generation including prompt handling.",
        "",
        "| Budget | File | Right | Cutoff | Format | Decision | Citation | Tokens | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *profiles,
        "",
        "The six-answer and nine-answer tests have 24 records per subject. Below and Less than each include the same affirmative questions. Kept and lost use the same budget and same prompts as the indicated reference. A dash marks a reference still pending.",
        "",
        "| Budget | File | Test | Right | Parent kept | Parent lost | 120B kept | 120B lost |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *retention(all_groups),
    ]


if __name__ == "__main__":
    run(*sys.argv[1:])
