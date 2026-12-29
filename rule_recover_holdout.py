"""Blind comparison of two fixed reductions and all placement rules on new instances."""

import sys
from functools import lru_cache

import fresh_rank as previous
import order_play
import rule_recover_trial as trial
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

fit, m = trial.fit, trial.m
repeat = previous.repeat
live = previous.live
SEED = 571620
TASKS = "1ae335f368c5d0a77e564f87f56e8d2706cbaeed2e15d560e4bcdaeaa749fce4"
PINNED = "98df350c81fea5caf05deb845030708bb00f8796ec5a89437e7cb5646d138caf"
ROOT = m.ROOT / "holdout"
INPUTS = ROOT / "prompts.json"
INTACT = "intact"
TEACHER = "teacher"
EDITED = {k + "-" + method: (k, method) for k in m.BASES for method in m.METHODS}
FILES = (TEACHER, INTACT, *m.BASES, *EDITED)
FOLLOWUPS = {
    method: ("sequence4", method)
    for family in ("open", "self")
    for method in fit.FAMILIES[family]
}
STAGED = {method: ("sequence4", method) for method in fit.FAMILIES["stage"]}
ADAPTERS = {**EDITED, **FOLLOWUPS, **STAGED}
REFERENCES = {
    **{k: "sequence4-" + v for k, v in fit.opening.PLACEMENTS.items()},
    "self-short": "sequence4-spread",
    "self-chain": "self-short",
    "self-math": "self-short",
    "self-both": "self-math",
    "self-best": "self-both",
    "self-other": "self-both",
}


@lru_cache(maxsize=1)
def panel():
    cases, games = repeat.build_panel(SEED, ("FGT", "LYZ"), "recovery")
    if digest((cases, games)) != TASKS:
        raise ValueError("Different holdout")
    used = {q.prompt for pack in (repeat.panel(), previous.panel()) for q in pack[0]}
    prior = {
        g[0]
        for group in (
            repeat.panel()[1],
            previous.panel()[1],
            previous.guard.layouts(),
            live.pr.layouts(),
            order_play.layouts(),
        )
        for g in group
    }
    if used & {q.prompt for q in cases} or prior & {g[0] for g in games}:
        raise ValueError("Repeated question or controls")
    return cases, games


def validate(tokens):
    prompts = live.pr.prompts(*panel())
    ids = tokens["ids"]
    if tokens["digest"] != PINNED or digest((prompts, ids)) != PINNED:
        raise ValueError("Prompt drift")
    return dict(zip(prompts, ids, strict=True))


def inputs():
    tokens = repeat.tokenize(panel())
    validate(tokens)
    used = {
        tuple(p)
        for step in fit.lessons.checked(True)
        for group in step
        for p, _ in group
    }
    used.update(tuple(p) for group in m.inputs.checked() for _, p, _ in group)
    if any(tuple(p) in used for p in tokens["ids"]):
        raise ValueError("Overlap with calibration or training")
    write(INPUTS, tokens)
    validate(read(INPUTS))
    print("Held out", len(tokens["ids"]), "possible requests")


def marker(key):
    if key not in FILES and key not in ADAPTERS:
        raise ValueError("Unknown deployment")
    return ROOT / (key + ".json")


def plan(key):
    marker(key)
    cases, games = panel()
    role = TEACHER if key == TEACHER else m.layer_trial.INTACT
    cfg = {
        **previous.spec(role),
        "cases": digest(cases),
        "layouts": digest((live.GAME, games)),
        "inputs": PINNED,
        "seed": SEED,
    }
    if key == TEACHER:
        return cfg
    cfg.update(role="holdout-" + key, runtime=m.layer_trial.runtime.checked())
    if key != INTACT:
        k = key if key in m.BASES else ADAPTERS[key][0]
        spec = m.config(k)
        if cfg["model"] != spec["parent"]:
            raise ValueError("Unexpected student")
        cfg["model"] = spec["model"]
        if key in ADAPTERS:
            _, method = ADAPTERS[key]
            cfg["adapter"] = fit.checked(k, method)[method]["sha256"]
    return cfg


def jobs():
    from campaign import Work

    yield Work(
        "rule-recover-holdout-inputs",
        INPUTS,
        ("./torch-run", "rule_recover_holdout.py", "inputs"),
        (fit.lessons.DONE, previous.INPUTS),
    )
    yield from trials(FILES)


def trials(keys):
    from campaign import Work

    for key in keys:
        deps = [INPUTS]
        if key == TEACHER:
            start = ("./vllm-run", "memory_watch.py")
            deps.append(previous.marker(TEACHER))
        else:
            deps.append(marker(TEACHER))
            start = trial.t.job(m.BASES[0], "fresh").command[:-3]
            if key in m.BASES:
                deps.extend([marker(INTACT), m.large.TEST])
            elif key in ADAPTERS:
                k, method = ADAPTERS[key]
                deps.extend([marker(k), trial.marker(k, method, "fresh")])
                if key in FOLLOWUPS:
                    deps.extend([marker(REFERENCES[key]), marker(FILES[-1])])
        yield Work(
            "rule-recover-holdout-" + key,
            marker(key),
            (*start, "rule_recover_holdout.py", key),
            tuple(deps),
        )


def checked(key, path=None):
    doc = read(path or marker(key))
    scores = repeat.summary(doc, plan(key), tasks=panel())
    if len(doc["games"]) != len(panel()[1]) or len(
        {v["uid"] for v in doc["games"]}
    ) != len(panel()[1]):
        raise ValueError("Incomplete play")
    tokens = sum(n for _, calls in doc["calls"] for n, _ in calls)
    return scores, tokens


def run(key):
    cfg = plan(key)
    opts = {}
    if key != TEACHER:
        if key == INTACT:
            file, _ = m.layer_trial.file_info(m.layer_trial.INTACT)
        else:
            k = key if key in m.BASES else ADAPTERS[key][0]
            file = m.large.path(k)
        if checksum(file) != cfg["model"]:
            raise ValueError("Different deployment")
        opts = {"model_path": file, "executable": m.layer_trial.runtime.SERVER}
        if key in ADAPTERS:
            opts["adapter"] = fit.path(*ADAPTERS[key])
    dest = marker(key)
    tmp = dest.with_suffix(".trial.json")
    live.run_plan(tmp, cfg, panel_inputs=(*panel(), validate(read(INPUTS))), **opts)
    scores, tokens = checked(key, tmp)
    tmp.replace(dest)
    print("Held out", key, len(scores["pairs"]), len(scores["wins"]), tokens)


def completion_row(key, doc, scores, teacher, cases, layouts):
    from rule_sequence_games import partition

    actual = live.scores(doc, cases)
    best = {r["uid"]: r["correct"] or not r["done"] for r in doc["rows"]}
    ceiling = {k for k, v in live.paired_questions(cases, best)[0].items() if v}
    target = teacher["pairs"] - teacher["groups"]["evidence"]
    solved = scores["pairs"] - scores["groups"]["evidence"]
    if not solved <= ceiling or sum(actual.values()) != scores["answers"]:
        raise ValueError("Wrong decision ledger")
    kept = target & solved
    cutoff = (target & ceiling) - kept
    wrong = target - ceiling
    if len(kept) + len(cutoff) + len(wrong) != len(target):
        raise ValueError("Unaccounted teacher pair")
    states = [s for _, batch in doc["calls"] for _, s in batch][: len(cases)]
    failed = [s for s, r in zip(states, doc["rows"], strict=True) if not r["done"]]
    games = partition(doc["games"], layouts)
    return row(
        key,
        scores["answers"],
        len(failed),
        failed.count("limit"),
        len(solved),
        len(kept),
        len(cutoff),
        len(wrong),
        games[3] + games[4],
        games[5] + games[6],
        games[7] + games[8] + games[1] + games[2],
        games[0],
    )


def report():
    if not marker(TEACHER).exists():
        return []
    from rule_joint_report import categories

    primary, extra = ([], []), ([], [])
    results = {}
    failures = []
    for key in (*FILES, *FOLLOWUPS):
        rows, detail = extra if key in FOLLOWUPS else primary
        if not marker(key).exists():
            continue
        scores, tokens = checked(key)
        if key == TEACHER:
            reference_scores = scores
        failures.append(
            completion_row(key, read(marker(key)), scores, reference_scores, *panel())
        )
        results[key] = categories("fresh", scores)
        teacher = results[TEACHER]
        views = results[key]
        counts = []
        for name in ("All pairs", "games"):
            target = teacher[name][1]
            got = views[name][1]
            counts.extend((len(got), len(got & target), len(target - got)))
        rows.append(
            row(
                key,
                *counts,
                f"{tokens:,}",
                f"{scores['seconds']:.1f}",
                "–" if key == TEACHER else f"{scores['buffers']:,.2f}",
            )
        )
        if key in FOLLOWUPS:
            origin = results[REFERENCES[key]]
        elif key in EDITED:
            origin = results[EDITED[key][0]]
        elif key in m.BASES:
            origin = results[INTACT]
        else:
            origin = teacher
        for label, now in views.items():
            detail.append(
                row(key, label, *trial.t.b.compare(teacher[label], origin[label], now))
            )
    lines = [
        "### Do the repairs preserve reasoning on unseen instances?",
        "",
        "These [locked problems](ACTIVATIONS.md#can-the-repairs-transfer-to-unused-questions) use unseen instances in familiar formats. Each pair requires both answers. Games require two distinct tests and the exact final order. Every model can use up to 768 tokens per turn. The teacher uses native deliberation and the students reserve their last 27 tokens. Times sum inference calls. Tokens include game moves. Buffers cover the server allocations including the adapter.",
        "",
        "| File | Pairs /56 | Kept | Missed | Games /12 | Kept | Missed | Tokens | Seconds | MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *primary[0],
        "",
        "Reference is the teacher for the intact student, the intact student for a reduced file, and the corresponding reduced file before training for each adapter. Kept and Missed always refer to the 120B teacher.",
        "",
        "| File | Skill | Cases | Reference | Solved | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *primary[1],
        "",
    ]

    if extra[0]:
        lines += [
            "### Do the opening and calculation changes transfer to the locked questions?",
            "",
            "These are [separate follow-ups](ACTIVATIONS.md#can-the-opening-and-calculation-changes-transfer) on the same unseen instances. Each opening variant is compared to its original placement. Short compares with the original distributed adapter. Chain and Math compare with Short, Both with Math, and Best and Other with Both. Teacher retention always uses the original 120B result above.",
            "",
            "| File | Pairs /56 | Kept | Missed | Games /12 | Kept | Missed | Tokens | Seconds | MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *extra[0],
            "",
            "| File | Skill | Cases | Reference | Solved | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *extra[1],
            "",
        ]
    for key in STAGED:
        if marker(key).exists():
            failures.append(
                completion_row(
                    key, read(marker(key)), checked(key)[0], reference_scores, *panel()
                )
            )
    lines.extend(
        [
            "### How many lost pairs could finishing an answer recover?",
            "",
            "The first three counts cover 112 individual questions. After limit counts unfinished replies where the student had already used all 741 work tokens and was given a separate answer field. The teacher has no such intervention. Unaided counts solved pairs out of 48. Of the teacher's 41 successes, Kept counts those retained. Unfinished only counts lost pairs that would be recovered if every missing reply became correct and all completed replies stayed fixed. Wrong counts pairs where at least one finished answer was incorrect. This is a bound on recovering missing answers alone.",
            "",
            "The last four counts partition the twelve games by the first failure. Test one and Test two count a missing or invalid move. Final counts a failure to give the exact required order after two valid tests. A finished reply can still be invalid.",
            "",
            "| File | Correct | Unfinished | After limit | Unaided | Kept | Unfinished only | Wrong | Test one | Test two | Final | Won |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *failures,
            "",
        ]
    )
    return lines


if __name__ == "__main__":
    if sys.argv[1] == "inputs":
        inputs()
    else:
        run(sys.argv[1])
