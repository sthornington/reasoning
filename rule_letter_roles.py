"""Change one letter index while making the source of each character observable."""

import random
import re
import string
import sys
from collections import Counter
from functools import lru_cache
from itertools import product

import rule_budget_panel as p
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import Case, digest
from width_study import read

h, t = p.h, p.t
live = h.live
ROOT = p.ROOT / "letters"
INPUTS = ROOT / "tokens.json"
N = 16
SEED = 3489521
ROLES = (p.TEACHER, p.PARENT, "half-high", "contrast-site")
INDEX = {1: "second", 2: "third"}
ORDERS = ("tail-first", "middle-first")
TASKS = "94db811df5ce8937787f08ceb8a3e62a10602cb5e2cdc238404693673d149f13"
PIN = "ddc580df7e4093600ca5f9922b03ccc278bf3c1cef61c887d4d9dd9163bb8435"


@lru_cache(maxsize=1)
def families():
    rng = random.Random(SEED)
    seen = set()
    for items in (
        p.panel()[0],
        h.panel()[0],
        h.repeat.panel()[0],
        h.previous.panel()[0],
    ):
        for q in items:
            if q.domain == "riddle":
                seen.update(re.findall(r"letter of ([a-z]{4})\.", q.prompt))
    material = []
    while len(material) < N:
        letters = rng.sample(string.ascii_lowercase, 12)
        words = tuple("".join(letters[i : i + 4]) for i in range(0, 12, 4))
        if seen.intersection(words):
            continue
        seen.update(words)
        material.append(words)
    return tuple(material)


def layout():
    return product(range(N), ORDERS, INDEX, INDEX)


def question(i, order, tail, middle):
    a, b, c = families()[i]
    side = "first" if i % 2 == 0 else "last"
    clues = [
        f"My tail is the {INDEX[tail]} letter of {b}.",
        f"My middle is the {INDEX[middle]} letter of {c}.",
    ]
    if order == ORDERS[1]:
        clues.reverse()
    prompt = (
        f"I have three letters. My head is the {side} letter of {a}. "
        + " ".join(clues)
        + " What am I? Give only the three lowercase letters."
    )
    return Case(
        f"letters-{i}-{order}-{tail}-{middle}",
        order,
        prompt,
        a[0 if side == "first" else -1] + c[middle] + b[tail],
    )


@lru_cache(maxsize=1)
def cases():
    return tuple(question(*k) for k in layout())


def validate(tokens):
    prompts = live.pr.prompts(cases(), [])
    ids = tokens["ids"]
    if (
        len(set(prompts)) != 8 * N
        or digest(cases()) != TASKS
        or digest((prompts, ids)) != PIN
        or tokens["digest"] != PIN
    ):
        raise ValueError("Different letter panel")
    bank = dict(zip(prompts, ids, strict=True))
    rows = {
        k: bank[live.DIRECT, q.prompt] for k, q in zip(layout(), cases(), strict=True)
    }
    for (i, order, a, b), x in rows.items():
        for key in ((i, order, 3 - a, b), (i, order, a, 3 - b)):
            if sum(u != v for u, v in zip(x, rows[key], strict=True)) != 1:
                raise ValueError("Ordinal must change one token")
    return bank


def prepare():
    tokens = h.repeat.tokenize((cases(), []))
    bank = validate(tokens)
    prior = {tuple(seq) for seq in read(p.INPUTS)["ids"]}
    for step in h.fit.lessons.checked(True):
        for lesson in step:
            prior.update(tuple(seq) for seq, _ in lesson)
    if prior & {tuple(v) for v in bank.values()}:
        raise ValueError("Overlap with previous questions")
    ROOT.mkdir(parents=True, exist_ok=True)
    write(INPUTS, tokens)
    print("Verified letter interventions", len(bank), flush=True)


def marker(role):
    if role not in ROLES:
        raise ValueError("Unknown deployment")
    return ROOT / (role + ".json")


def jobs():
    from campaign import Work

    yield Work(
        "letter-roles-inputs",
        INPUTS,
        ("./torch-run", "rule_letter_roles.py", "prepare"),
        (p.INPUTS, h.fit.lessons.DONE),
    )
    for role in ROLES:
        prefix = (
            ("./vllm-run", "memory_watch.py")
            if role == p.TEACHER
            else t.job(role, "fresh").command[:-3]
        )
        deps = [p.marker(role), INPUTS]
        if role != p.TEACHER:
            deps.append(marker(p.TEACHER))
        yield Work(
            "letter-roles-" + role,
            marker(role),
            (*prefix, "rule_letter_roles.py", role),
            tuple(deps),
        )


def plan(role):
    marker(role)
    return {
        **p.plan(role),
        "role": p.TEACHER if role == p.TEACHER else "letters-" + role,
        "cases": TASKS,
        "inputs": PIN,
        "layouts": digest((live.GAME, [])),
        "seed": SEED,
    }


def checked(role, file=None):
    doc = read(file or marker(role))
    cfg = plan(role)
    live.verify_panel_inputs(cfg, (cases(), [], validate(read(INPUTS))))
    _, pairs, groups = live.check_panel(doc, cfg, cases(), [])
    if len(pairs) != 4 * N or set(groups) != set(ORDERS) or doc["games"]:
        raise ValueError("Wrong puzzle families")
    return doc


def run(role):
    cfg = plan(role)
    opts = {}
    if role != p.TEACHER:
        study, _ = t.family(role)
        model = (
            t.anchor.m.layer_trial.file_info(t.anchor.MODEL)[0]
            if role == p.PARENT
            else study.model(role)
        )
        adapter = study.path(role)
        opts = {
            "model_path": model,
            "adapter": adapter,
            "executable": h.m.layer_trial.runtime.SERVER,
        }
        if (checksum(model), checksum(adapter)) != (cfg["model"], cfg["adapter"]):
            raise ValueError("Unmatched model")
    tmp = marker(role).with_suffix(".pending.json")
    live.run_plan(tmp, cfg, panel_inputs=(cases(), [], validate(read(INPUTS))), **opts)
    doc = checked(role, tmp)
    if role != p.TEACHER and (checksum(model), checksum(adapter)) != (
        cfg["model"],
        cfg["adapter"],
    ):
        raise ValueError("Changed deployment")
    tmp.replace(marker(role))
    print(
        "Verified letter roles",
        role,
        sum(r["correct"] for r in doc["rows"]),
        flush=True,
    )


def outputs(doc):
    values = {}
    for k, q, r in zip(layout(), cases(), doc["rows"], strict=True):
        pred = r["pred"].strip().casefold() if r["done"] else ""
        if r["uid"] != q.uid or r["correct"] != (pred == q.answer):
            raise ValueError("Incorrect answer key")
        values[k] = pred if re.fullmatch("[a-z]{3}", pred) else ""
    return values


def origin(k, answer, role):
    i, _, tail, middle = k
    if role not in ("tail", "middle"):
        raise ValueError("Unknown role")
    if not answer:
        return "invalid"
    _, b, c = families()[i]
    got = answer[1 if role == "middle" else 2]
    word, other, index = (c, b, middle) if role == "middle" else (b, c, tail)
    if got == word[index]:
        return "right"
    if got == word[3 - index]:
        return "opposite"
    if got in word:
        return "edge"
    if got in other:
        return "other"
    return "elsewhere"


def hits(values, order, role):
    result = set()
    for i, x in product(range(N), INDEX):
        ids = [
            (i, order, x, j) if role == "middle" else (i, order, j, x) for j in INDEX
        ]
        if all(values[k] == question(*k).answer for k in ids):
            result.add((i, x))
    return result


def full(values):
    return {
        i
        for i in range(N)
        if all(values[k] == question(*k).answer for k in layout() if k[0] == i)
    }


def report():
    if not marker(p.TEACHER).is_file():
        return []
    details, switch, summary = [], [], []
    for name in ROLES:
        if not marker(name).exists():
            continue
        doc = checked(name)
        values = outputs(doc)
        if name == p.TEACHER:
            teacher = values
        yes = full(values)
        goal = full(teacher)
        summary.append(
            row(
                name,
                sum(values[k] == question(*k).answer for k in values),
                len(yes),
                len(yes & goal),
                len(goal - yes),
                sum(r["length"] for r in doc["rows"]),
                f"{sum(v[0] for v in doc['calls']):.2f}",
            )
        )
        for role in ("middle", "tail"):
            for order in ORDERS:
                successes = hits(values, order, role)
                ref = hits(teacher, order, role)
                switch.append(
                    row(
                        name,
                        role,
                        order,
                        len(successes),
                        len(ref),
                        len(ref & successes),
                        len(ref - successes),
                    )
                )
                for j, title in INDEX.items():
                    bins = Counter(
                        origin(k, v, role)
                        for k, v in values.items()
                        if k[1] == order and k[3 if role == "middle" else 2] == j
                    )
                    if sum(bins.values()) != 2 * N:
                        raise ValueError("Lost role")
                    details.append(
                        row(
                            name,
                            role,
                            order,
                            title,
                            *(
                                bins[label]
                                for label in (
                                    "right",
                                    "opposite",
                                    "edge",
                                    "other",
                                    "elsewhere",
                                    "invalid",
                                )
                            ),
                        )
                    )
    return [
        "### Which letter positions survive a one-word change?",
        "",
        "The [distinct letter test](ACTIVATIONS.md#does-the-student-use-the-ordinal-or-the-output-position) varies two indices and the order of the clues. Each of sixteen families has eight versions. All eight requires all three letters correct in every version. Kept and missed refer to the teacher on the same families. Generation allows 768 tokens per question. The teacher uses a different engine.",
        "",
        "| File | Correct /128 | All eight /16 | Kept | Missed | Tokens | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *summary,
        "",
        "Each switch changes only one ordinal. Both three-letter outputs must be correct. Each family contributes two switches per row. Rows share prompts.",
        "",
        "| File | Changed clue | Order | Both /32 | Teacher | Kept | Missed |",
        "|---|---|---|---:|---:|---:|---:|",
        *switch,
        "",
        "Each row classifies the letter in the requested output position. Opposite means the other inner letter of that word. Edge means the first or last. Other word refers to the other inner-letter clue. Elsewhere includes the head word and letters absent from the question words. Invalid includes malformed or unfinished replies. Partial answers earn no task credit.",
        "",
        "| File | Role | Order | Index | Right | Opposite | Edge | Other word | Elsewhere | Invalid |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *details,
        "",
    ]


if __name__ == "__main__":
    prepare() if sys.argv[1] == "prepare" else run(sys.argv[1])
