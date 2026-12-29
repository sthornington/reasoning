"""Freeze a further autonomous reasoning sample for the two allocation rules."""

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
            if role in (*t.budget.ARMS, *t.local.ARMS, *t.handoff.ARMS):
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
        if role in (*t.budget.ARMS, *t.local.ARMS, *t.handoff.ARMS):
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


def report():
    if not marker(TEACHER).is_file():
        return []
    import rule_anchor_report as compare
    import rule_conservation
    from rule_joint_report import categories

    counts = []
    rows = []
    scores = {}
    for role in ROLES:
        if not marker(role).is_file():
            continue
        doc, current = checked(role)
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
        if role in (*t.budget.ARMS, *t.local.ARMS, *t.handoff.ARMS):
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
        *compare.table(rows),
    ]


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run(sys.argv[1])
