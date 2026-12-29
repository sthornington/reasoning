"""Unseen four-slot permutation problems with clues, explicit rules and controls."""

import random
import secrets
import string
import sys
from collections import Counter
from itertools import permutations, product

import rule_budget_panel as panel
import rule_cold_room as cold
from followups import row
from inquiry import write
from skills_probe import Case, digest
from width_study import read

h, t, live = panel.h, panel.t, panel.h.live
TEACHER = panel.TEACHER
ROLES = (
    TEACHER,
    "during",
    "half-high",
    t.slope.ARMS[0],
    t.tradeoff.ARMS[2],
    *t.paired.ARMS,
)
ROOT = panel.ROOT / "slots"
DRAW = ROOT / "draw.json"
INPUTS = ROOT / "inputs.json"
# A matching of the permutation graph. Each output transposition occurs twice.
EDGES = (
    (0, 6),
    (1, 7),
    (2, 8),
    (3, 22),
    (4, 5),
    (9, 11),
    (10, 16),
    (12, 17),
    (13, 15),
    (14, 20),
    (18, 19),
    (21, 23),
)
ORDERS = list(permutations(range(4)))
MODES = ("induce", "given")
TYPES = ("change", "stable")


def apply(text, order):
    return "".join(text[j] for j in order)


def families(seed):
    rng = random.Random(seed)
    inputs, outputs = [rng.choice(ORDERS) for _ in range(2)]
    rules = [
        tuple(inputs[i] for i in output)
        for output in (tuple(p[i] for i in outputs) for p in ORDERS)
    ]
    edges = list(EDGES)
    rng.shuffle(edges)
    for n, edge in enumerate(edges):
        a, b = [rules[i] for i in rng.sample(edge, 2)]
        x, y = [j for j in a if a.index(j) != b.index(j)]
        u, v = [j for j in a if a.index(j) == b.index(j)]
        chars = iter(rng.sample(string.ascii_lowercase, 12))

        def word(pair=None, chars=chars):
            letters = [next(chars) for _ in range(4)]
            if pair:
                i, j = pair
                letters[j] = letters[i]
            return "".join(letters)

        fixed = word((x, y))
        varying = word((u, v))
        query = word()
        same = list(query)
        same[y] = same[x]
        examples = [fixed, varying]
        if n % 2:
            examples.reverse()
        yield (a, b), examples, (query, "".join(same))


def problem(n, mode, kind, j, rule, examples, query):
    lines = [
        "A machine rearranges four lowercase letters. It uses the same order of input positions every time, each position exactly once."
    ]
    lines.extend(f"{x} becomes {apply(x, rule)}." for x in examples)
    if mode == "given":
        lines.append(
            "The output reads input positions "
            + " ".join(str(i + 1) for i in rule)
            + " in that order, counting from 1."
        )
    lines.append(f"What does {query} become? Give only the four lowercase letters.")
    return Case(
        f"slots-{n}-{mode}-{kind}-{j}",
        mode + "-" + kind,
        "\n".join(lines),
        apply(query, rule),
    )


def cases(seed):
    items = []
    changes = Counter()
    seen = set()
    for n, (rules, examples, queries) in enumerate(families(seed)):
        a, b = rules
        seen.update(rules)
        changes[tuple(i for i in range(4) if a[i] != b[i])] += 1
        for rule in rules:
            candidates = [
                {p for p in ORDERS if apply(x, p) == apply(x, rule)} for x in examples
            ]
            if list(map(len, candidates)) != [2, 2] or set.intersection(
                *candidates
            ) != {rule}:
                raise ValueError("Demonstrations must jointly identify one rule")
        for mode, kind in product(MODES, TYPES):
            query = queries[TYPES.index(kind)]
            pair = [
                problem(n, mode, kind, j, r, examples, query)
                for j, r in enumerate(rules)
            ]
            if (pair[0].answer != pair[1].answer) != (kind == "change"):
                raise ValueError("Wrong reversal")
            if (
                mode == "induce"
                and sum(
                    x != y for x, y in zip(pair[0].prompt, pair[1].prompt, strict=True)
                )
                != 2
            ):
                raise ValueError("Expected one swapped pair of letters")
            items.extend(pair)
    if (
        len(seen) != 24
        or len(changes) != 6
        or set(changes.values()) != {2}
        or len({q.prompt for q in items}) != 96
        or len({q.uid for q in items}) != 96
    ):
        raise ValueError("Repeated questions or unbalanced rules")
    return items


def marker(role):
    if role not in ROLES:
        raise ValueError("Unknown participant")
    return ROOT / (role + ".json")


def jobs():
    from campaign import Work

    yield Work(
        "slot-rules-draw",
        INPUTS,
        ("./torch-run", "rule_slot_rules.py", "prepare"),
        (cold.d.READY, panel.INPUTS),
    )
    for role in ROLES:
        deps = [INPUTS]
        if role == TEACHER:
            prefix = ("./vllm-run", "memory_watch.py")
        else:
            prefix = t.job(role, "fresh").command[:-3]
            deps.extend((marker(TEACHER), t.marker(role, "direct")))
        yield Work(
            "slot-rules-" + role,
            marker(role),
            (*prefix, "rule_slot_rules.py", role),
            tuple(deps),
        )


def roster():
    frozen = read(cold.d.READY)
    if frozen["models"] != read(cold.d.DRAW)["models"]:
        raise ValueError("Unmatched roster")
    return {role: frozen["models"][role] for role in ROLES}


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    models = roster()
    if not DRAW.exists():
        write(DRAW, {"seed": secrets.randbits(64), "models": models})
    draw = read(DRAW)
    if draw["models"] != models:
        raise ValueError("Changed files after drawing tasks")
    tasks = cases(draw["seed"])
    tokens = h.repeat.tokenize((tasks, []))
    used = {tuple(p) for p in read(panel.INPUTS)["ids"]}
    used.update(
        tuple(p)
        for step in h.fit.opening.checked(True)
        for group in step
        for p, _ in group
    )
    if used & {tuple(p) for p in tokens["ids"]}:
        raise ValueError("Prompt overlaps with lessons or earlier evaluation")
    record = {"cases": digest(tasks), "draw": digest(draw), "tokens": tokens}
    verify_inputs(record)
    write(INPUTS, record)
    print("Verified 24 rules and 96 independent questions", flush=True)


def verify_inputs(doc):
    draw = read(DRAW)
    tasks = cases(draw["seed"])
    prompts = live.pr.prompts(tasks, [])
    tokens = doc["tokens"]
    if (
        doc["draw"] != digest(draw)
        or draw["models"] != roster()
        or doc["cases"] != digest(tasks)
        or digest((prompts, tokens["ids"])) != tokens["digest"]
        or len({tuple(x) for x in tokens["ids"]}) != 96
        or max(map(len, tokens["ids"])) + live.BUDGET >= 1536
    ):
        raise ValueError("Changed task inputs or invalid context length")
    return tasks, [], dict(zip(prompts, tokens["ids"], strict=True))


def plan(role, doc):
    marker(role)
    cfg = {
        **h.plan(TEACHER if role == TEACHER else h.INTACT),
        "cases": doc["cases"],
        "layouts": digest((live.GAME, [])),
        "inputs": doc["tokens"]["digest"],
        "draw": doc["draw"],
    }
    cfg.pop("seed", None)
    model = roster()[role]
    if role == TEACHER:
        if cfg["model"] != model["model"]:
            raise ValueError("Different teacher revision")
    else:
        if cfg["runtime"] != model["runtime"]:
            raise ValueError("Changed inference engine")
        cfg.update(role="slots-" + role, model=model["model"], adapter=model["adapter"])
    return cfg


def checked(role, file=None):
    doc = read(INPUTS)
    tasks = verify_inputs(doc)
    cfg = plan(role, doc)
    live.verify_panel_inputs(cfg, tasks)
    data = read(file or marker(role))
    _, correct, groups = live.check_panel(data, cfg, *tasks[:2])
    if len(correct) != 48 or len(groups) != 4 or data["games"]:
        raise ValueError("Changed pair count")
    return {
        k: {int(uid.split("-")[1]) for uid in ids if correct[uid]}
        for k, ids in groups.items()
    }, data


def run(role):
    doc = read(INPUTS)
    cfg = plan(role, doc)
    args = {}
    if role != TEACHER:
        base, adapter = cold.w.files(role)
        cold.verify(role, roster()[role])
        args.update(
            model_path=base, adapter=adapter, executable=h.m.layer_trial.runtime.SERVER
        )
    tmp = marker(role).with_suffix(".pending.json")
    live.run_plan(tmp, cfg, panel_inputs=verify_inputs(doc), **args)
    scores, _ = checked(role, tmp)
    if role != TEACHER:
        cold.verify_files(role, roster()[role])
    tmp.replace(marker(role))
    print(
        "Verified rule transfer",
        role,
        {k: len(x) for k, x in scores.items()},
        flush=True,
    )


def report():
    if not marker(TEACHER).is_file():
        return []
    table = []
    paired = []
    costs = []
    scores = {}
    for role in ROLES:
        if not marker(role).is_file():
            continue
        hits, doc = checked(role)
        scores[role] = hits
        rows = doc["rows"]
        costs.append(
            row(
                role,
                sum(x["correct"] for x in rows),
                sum(not x["done"] for x in rows),
                sum(x["length"] for x in rows),
                f"{sum(z[0] for z in doc['calls']):.2f}",
                f"{sum(doc['buffers'].values()):,.1f}" if doc["buffers"] else "–",
            )
        )
        for mode in MODES:
            hits[mode + "-both"] = hits[mode + "-change"] & hits[mode + "-stable"]
            for kind in (*TYPES, "both"):
                key = mode + "-" + kind
                a, b = hits[key], scores[TEACHER][key]
                table.append(
                    row(
                        role,
                        mode,
                        kind,
                        len(a),
                        len(b),
                        len(a & b),
                        len(b - a),
                        len(a - b),
                    )
                )
        for kind in (*TYPES, "both"):
            a, b = hits["induce-" + kind], hits["given-" + kind]
            paired.append(
                row(role, kind, len(b - a), len(a - b), len(a & b), 12 - len(a | b))
            )
    return [
        "### Did the student infer a rule from two ambiguous examples?",
        "",
        "The [private permutation trial](ACTIVATIONS.md#can-the-student-combine-two-incomplete-examples) uses 12 families. Change requires both different answers when the inferred order changes. Stable requires both identical answers when the change is irrelevant. Both requires all four answers. Given adds the exact order. Kept, missed and added compare each file with the teacher on the same families.",
        "",
        "| File | Mode | Test | Solved /12 | Teacher | Kept | Missed | Added |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *table,
        "",
        "Each row below counts the same 12 families under both instructions. Given only counts cases that succeeded only with the order supplied.",
        "",
        "| File | Test | Given only | Induced only | Both instructions | Neither |",
        "|---|---|---:|---:|---:|---:|",
        *paired,
        "",
        "All participants have 768 tokens per question. The teacher uses its native decoder. Students reserve space to answer. Runtime includes generation only. Student memory sums server buffers.",
        "",
        "| File | Correct /96 | Timeouts | Tokens | Seconds | MiB |",
        "|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


if __name__ == "__main__":
    prepare() if sys.argv[1] == "prepare" else run(sys.argv[1])
