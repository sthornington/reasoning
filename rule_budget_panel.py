"""Freeze a further autonomous reasoning sample for the two allocation rules."""

import re
import sys
from functools import lru_cache

import rule_anchor_trial as t
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

h = t.holdout
ROOT = t.narrow.ROOT / "allocation-panel"
INPUTS = ROOT / "prompts.json"
SEED = 804263
TASKS = "1d4b15d23d641b32fa58425d159cd504b72a63bbe6f82ecf783d721242393dc0"
PIN = "471df110c618ca0d1fc5e6a2b9499ca7c8991ae72be8cfbda62fd05c34a38eb2"
TEACHER = "teacher"
PARENT = "during"
ROLES = (
    TEACHER,
    PARENT,
    "slice",
    "shield",
    *t.budget.ARMS,
    *t.local.ARMS,
    *t.handoff.ARMS,
    *t.mix.ARMS,
    *t.center.ARMS,
    *t.contrast.ARMS,
    *t.port.ARMS,
    *t.groups.ARMS,
    *t.gates.ARMS,
    *t.pull.ARMS,
    *t.sites.ARMS,
    *t.slope.ARMS,
    *t.calc.ARMS,
    *t.tradeoff.ARMS,
    *t.paired.ARMS,
    *t.spaces.ARMS,
    *t.math_guard.ARMS,
    *t.compact.ARMS,
    *t.compact_math.ARMS,
    *t.vote.ARMS,
)


@lru_cache(maxsize=1)
def panel():
    tasks = h.repeat.build_panel(SEED, ("MDW", "KRS"), "allocation")
    prior = [h.repeat.panel(), h.previous.panel(), h.panel()]
    used = {q.prompt for group, _ in prior for q in group}
    sets = [games for _, games in prior] + [
        h.previous.guard.layouts(),
        h.live.pr.layouts(),
        h.order_play.layouts(),
    ]
    letters = {g[0] for layouts in sets for g in layouts}
    if (
        digest(tasks) != TASKS
        or any(q.prompt in used for q in tasks[0])
        or any(g[0] in letters for g in tasks[1])
    ):
        raise ValueError("Wrong or repeated instances")
    return tasks


def validate(data):
    ps = h.live.pr.prompts(*panel())
    ids = data["ids"]
    if data["digest"] != PIN or digest((ps, ids)) != PIN:
        raise ValueError("Tokens changed")
    return dict(zip(ps, ids, strict=True))


def prepare():
    from transformers import AutoTokenizer

    tokens = h.repeat.tokenize(panel())
    validate(tokens)
    tok = AutoTokenizer.from_pretrained(
        h.live.LAB / h.live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    supplied = t.budget.b.inputs(tok)
    if digest(supplied) != t.budget.PIN:
        raise ValueError("Changed selection tasks")
    used = {
        tuple(p)
        for step in h.fit.lessons.checked(True)
        for group in step
        for p, _ in group
    }
    used.update(
        tuple(p) for step in h.fit.opening.checked() for group in step for p, _ in group
    )
    used.update(tuple(p) for group in h.m.inputs.checked() for _, p, _ in group)
    local_inputs = t.local.m.inputs(tok)
    if digest(local_inputs) != t.local.PIN:
        raise ValueError("Changed local reconstruction tasks")
    used.update(
        tuple(p)
        for part in local_inputs.values()
        for group in part.values()
        for p, _ in group
    )
    used.update(
        tuple(p)
        for part in supplied.values()
        for group in part.values()
        for p, _ in group
    )
    if any(tuple(p) in used for p in tokens["ids"]):
        raise ValueError("Train and test overlap")
    write(INPUTS, tokens)
    validate(read(INPUTS))


def marker(role):
    if role not in ROLES:
        raise ValueError("Unexpected participant")
    return ROOT / (role + ".json")


def jobs(prioritize=()):
    from campaign import Work

    yield Work(
        "budget-panel-inputs",
        INPUTS,
        ("./torch-run", "rule_budget_panel.py", "prepare"),
        (h.INPUTS, t.choice.DONE),
    )
    if len(set(prioritize)) != len(prioritize) or not set(prioritize) <= set(ROLES[2:]):
        raise ValueError("Unknown or repeated comparison")
    for role in (
        *ROLES[:2],
        *prioritize,
        *(r for r in ROLES[2:] if r not in prioritize),
    ):
        deps = [INPUTS]
        if role == TEACHER:
            launch = ("./vllm-run", "memory_watch.py")
            deps.extend((h.marker(TEACHER), *[s.DONE for s in t.budget.STUDIES]))
        else:
            launch = t.job(role, "fresh").command[:-3]
            study, reset = t.family(role)
            deps.extend((marker(TEACHER), study.DONE))
            if role != PARENT:
                deps.append(marker(PARENT))
            if study in t.PACKED_STUDIES:
                deps.extend(t.marker(reset, key) for key in t.live.PANELS)
        yield Work(
            "budget-panel-" + role,
            marker(role),
            (*launch, "rule_budget_panel.py", role),
            tuple(deps),
        )


def plan(role):
    marker(role)
    cases, games = panel()
    cfg = {
        **h.plan(TEACHER if role == TEACHER else h.INTACT),
        "cases": digest(cases),
        "layouts": digest((h.live.GAME, games)),
        "inputs": PIN,
        "seed": SEED,
    }
    if role != TEACHER:
        control = t.config(role, "fresh")
        cfg.update(
            role="allocation-" + role,
            model=control["model"],
            adapter=control["adapter"],
        )
    return cfg


def checked(role, path=None):
    data = read(path or marker(role))
    result = h.repeat.summary(data, plan(role), tasks=panel())
    if len({g["uid"] for g in data["games"]}) != 12:
        raise ValueError("Game coverage changed")
    return data, result


def run(role):
    cfg = plan(role)
    opts = {}
    if role != TEACHER:
        owned, _ = t.family(role)
        model = t.narrow.MODEL
        if role == PARENT:
            model = t.anchor.m.layer_trial.file_info(t.anchor.MODEL)[0]
        if owned in t.PACKED_STUDIES:
            model = owned.model(role)
        adapter = owned.path(role)
        if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Different participant")
        opts = {
            "model_path": model,
            "executable": h.m.layer_trial.runtime.SERVER,
            "adapter": adapter,
        }
    tmp = marker(role).with_suffix(".pending.json")
    h.live.run_plan(tmp, cfg, panel_inputs=(*panel(), validate(read(INPUTS))), **opts)
    _, result = checked(role, tmp)
    tmp.replace(marker(role))
    print(
        "Verified allocation sample",
        role,
        len(result["pairs"]),
        len(result["wins"]),
        flush=True,
    )


def completion(rows, baseline, budget):
    """Partition misses and distinguish teacher timeouts from completed answers."""
    teacher = {v["uid"]: v for v in baseline}
    current = {v["uid"]: v for v in rows}
    if (
        len(teacher) != len(baseline)
        or len(current) != len(rows)
        or teacher.keys() != current.keys()
    ):
        raise ValueError("Unmatched questions")
    result = {}
    for key, v in current.items():
        old = teacher[key]
        if old["domain"] != v["domain"]:
            raise ValueError("Changed domain")
        for answer in (old, v):
            if not 0 < answer["length"] <= budget or (
                answer["correct"] and not answer["done"]
            ):
                raise ValueError("Unmatched response accounting")
        counts = result.setdefault(v["domain"], [0] * 9)
        if v["correct"]:
            counts[0] += 1
            if old["correct"]:
                counts[4] += 1
            elif old["done"]:
                counts[6] += 1
            else:
                counts[7] += 1
        else:
            counts[5] += int(old["correct"])
            if v["done"]:
                counts[1] += 1
            elif v["length"] == budget:
                counts[2] += 1
            else:
                counts[3] += 1
        counts[8] += v["length"]
    return result


def riddle_counts(cases, records):
    """Check the key independently using the three invented source strings."""
    valid = 0
    letters = [0] * 3
    exact = 0
    for q, r in zip(cases, records, strict=True):
        if q.domain != "riddle":
            continue
        match = re.fullmatch(
            r"I have three letters\. My head is the (first|last) letter of ([a-z]{4})\. "
            r"My tail is the second letter of ([a-z]{4})\. My middle is the third letter of ([a-z]{4})\. "
            r"What am I\? Give only the three lowercase letters\.",
            q.prompt,
        )
        if match is None or q.uid != r["uid"]:
            raise ValueError("Changed word riddle")
        side, a, b, c = match.groups()
        target = a[0 if side == "first" else -1] + c[2] + b[1]
        answer = r["pred"].strip().casefold() if r["done"] else ""
        if q.answer != target or r["correct"] != (target == answer):
            raise ValueError("Wrong answer key")
        if re.fullmatch("[a-z]{3}", answer):
            valid += 1
            for i, v in enumerate(answer):
                letters[i] += int(target[i] == v)
            exact += int(answer == target)
    return [valid, *letters, exact]


def overlap(teacher, high, low, half_high, half_low):
    """Count shared successes using case identities within a single skill."""
    keep = high | low | half_high | half_low
    return [
        len(teacher),
        len(teacher & high & half_high),
        len(teacher & low & half_low),
        len((teacher & high & half_high) - (low | half_low)),
        len((teacher & low & half_low) - (high | half_high)),
        len(teacher & high & low & half_high & half_low),
        len(teacher - keep),
    ]


def transfer(scores):
    keys = (TEACHER, *t.handoff.FIXED, *t.handoff.HALF)
    if not set(keys) <= scores.keys():
        return []

    def cases(key, skill):
        values = scores[key]
        if skill == "Unaided":
            return {v for v in values["All pairs"][1] if v[0] != "evidence"}
        return values[skill][1]

    rows = []
    for skill in (
        "Unaided",
        "balance",
        "order",
        "grid",
        "logic",
        "riddle",
        "rule",
        "evidence",
        "games",
    ):
        rows.append(row(skill, *overlap(*(cases(k, skill) for k in keys))))
    return [
        "### Did the same teacher successes survive at both sizes?",
        "",
        "Each count is restricted to cases the teacher solved. Both High requires success in Depth High and Half High on the same case. High only also requires both Low files to fail that case. The Low columns use the reverse comparison. All and None count cases solved by all four or missed by all four. Games use exact scoring. These columns overlap. The files share a student and the same draw, so a recurring difference is a lead for replication on another model.",
        "",
        "| Skill | Teacher | Both High | Both Low | High only | Low only | All | None |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not marker(TEACHER).is_file():
        return []
    import rule_anchor_report as compare
    import rule_conservation
    import rule_teacher_gaps
    from rule_joint_report import categories

    counts = []
    completions = []
    logic = []
    riddles = []
    for label, suite in (("fresh", t.c.fresh), ("locked", t.holdout)):
        for role in (TEACHER, PARENT):
            if role == TEACHER:
                path = suite.marker(role)
                if not path.is_file():
                    continue
                suite.checked(role)
            else:
                path = t.marker(role, label)
                if not path.is_file():
                    continue
                t.checked(role, label)
            doc = read(path)
            cases = suite.panel()[0]
            riddles.append(row(label, role, *riddle_counts(cases, doc["rows"])))
            logic.append(compare.logic.profile(label, role, cases, doc))
    reference = None
    rows = []
    scores = {}
    for role in ROLES:
        if not marker(role).is_file():
            continue
        doc, current = checked(role)
        riddles.append(row("draw", role, *riddle_counts(panel()[0], doc["rows"])))
        logic.append(compare.logic.profile("draw", role, panel()[0], doc))
        if role == TEACHER:
            reference = doc["rows"]
        breakdown = completion(doc["rows"], reference, doc["plan"]["budget"])
        if len(breakdown) != 7 or any(sum(v[:4]) != 16 for v in breakdown.values()):
            raise ValueError("Unexpected sample coverage")
        for name, values in breakdown.items():
            completions.append(row(role, name, *values))
        _, games = rule_conservation.count(doc, *panel())
        pos = categories("fresh", current)
        scores[role] = pos
        teacher = scores[TEACHER]
        keys = {k for k in pos if k not in ("All pairs", "games", "evidence")}
        if len(keys) != 6:
            raise ValueError("Wrong skill count")
        tokens = sum(n for _, entries in doc["calls"] for n, _ in entries)
        counts.append(
            row(
                role,
                current["answers"],
                sum(len(pos[k][1]) for k in keys),
                sum(len(teacher[k][1] - pos[k][1]) for k in keys),
                len(pos["evidence"][1]),
                *games[:4],
                tokens,
                f"{current['seconds']:.2f}",
                "—" if role == TEACHER else f"{current['buffers']:,.2f}",
            )
        )
        if role == TEACHER:
            continue
        refs = [TEACHER] if role == PARENT else [PARENT]
        if t.family(role)[0] in t.PACKED_STUDIES:
            refs.extend(
                k
                for k in t.family(role)[0].CONTROLS[role]
                if k != PARENT and k in scores
            )
        for ref in refs:
            rows.extend(
                compare.contrasts(
                    "draw", role, ref, teacher, scores[ref], pos, tuple(teacher)
                )
            )
    return [
        "### Did the allocation choices work on a new draw?",
        "",
        "The [independent sample](ACTIVATIONS.md#do-the-two-allocation-rules-transfer-to-another-draw) has 112 questions in pairs and twelve games. Missed counts the teacher's unaided pairs lost. Two tests counts games with both legal probes. Strict requires the exact answer. Separated adds correct orders with extra separators and Order includes those games. Tokens and generation time include game turns. The teacher uses a different inference engine. Only the students have comparable server buffer measurements.",
        "",
        "| File | Answers | Unaided /48 | Missed | Evidence /8 | Two tests | Strict /12 | Separated | Order | Tokens | Seconds | MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *counts,
        "",
        "Both sides have up to 768 tokens per question or game turn. The teacher chooses when to stop. Students reserve the last 27 tokens for ending their work and giving an answer. These are comparisons of the configured systems.",
        "",
        "Each row below covers 16 individual questions. Wrong includes completed replies that fail exact scoring. Limit counts unfinished replies at the token cap. Early counts other unfinished replies. Kept and Lost compare the same teacher successes. The two gains columns count answers the student solved when the teacher finished incorrectly or left the answer unfinished. Tokens exclude games.",
        "",
        "| File | Skill | Correct | Wrong | Limit | Early | Kept | Lost | Gains after wrong | Gains after unfinished | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *completions,
        "",
        "Each word riddle asks for three letters from invented strings. First, Middle and Last count matches to the correct output positions among all 16 questions. Only replies with three letters earn any position credit here. Exact requires all three. Draw is the new sample. Fresh and Locked are the earlier comparisons on separate questions from the same generators.",
        "",
        "| Panel | File | Three letters | First | Middle | Last | Exact |",
        "|---|---|---:|---:|---:|---:|---:|",
        *riddles,
        "",
        *compare.logic.table(logic),
        *compare.table(rows),
        *transfer(scores),
        *rule_teacher_gaps.report(scores),
    ]


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run(sys.argv[1])
