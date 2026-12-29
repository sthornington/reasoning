"""Paired transfer under equivalent wording and changed clue sizes, without fitting."""

import argparse
import itertools
import random
import re
import sys
from collections import Counter
from functools import lru_cache

import rule_factor as f
from inquiry import write
from skills_probe import Case, digest
from width_study import read

r, direct = f.r, f.names.direct
FILES = (r.BASE, f.g.ONE, *f.FILES, r.INTACT, "teacher")
ROOT = r.ROOT / "structure"
INPUTS = ROOT / "inputs.json"
SEED = 829763
FORMS = ("Pairs", "Complement", "Mixed")
N = len(r.NAMES)
SHORT, LONG = 24, 768
CASES = "bf7361a57753a14395466752c79418fa55da24b9ed47ee9fffd91cc88e4af08b"
TOKENS = "f20abe9aab3491ed6a823ae6fd8fd0f9ef3892ea531df9256bc5bb7f005d6f1d"


def counts(people, clauses):
    return {p: sum((p in subset) != neg for neg, subset in clauses) for p in people}


def solve(text):
    """Reconstruct all four truth counts from the text alone."""
    people = f.names.roles(text)
    intro, body = text.removesuffix(" Who holds it? Give only the name.").split(
        " true. "
    )
    (word,) = re.findall(
        r"Exactly (one|three) of these four statements (?:is|are)$", intro
    )
    clauses = []
    for line in body.removesuffix(".").split(". "):
        matched = re.fullmatch(
            r"The holder is (not )?(?:one of \[([A-Za-z, ]+)\]|([A-Za-z]+))", line
        )
        if not matched:
            raise ValueError("Bad statement")
        neg, many, one = matched.groups()
        listed = many.split(", ") if many else [one]
        if (
            len(set(listed)) != len(listed)
            or not set(listed) < set(people)
            or bool(many) != (len(listed) > 1)
        ):
            raise ValueError("Bad name list")
        clauses.append(set(people) - set(listed) if neg else set(listed))
    scores = {p: sum(p in clause for clause in clauses) for p in people}
    if len(clauses) != 4 or sorted(scores.values()) != [1, 2, 2, 3]:
        raise ValueError("Bad clue totals")
    (answer,) = [p for p, n in scores.items() if n == (1 if word == "one" else 3)]
    return scores, answer


def people_groups(rng):
    # Each column represents one logical role, independent of the candidate list.
    used = {
        frozenset(f.names.roles(q.prompt))
        for qs in r.validate_cases().values()
        for q in qs
        if q.domain == "logic"
    }
    for _ in range(10000):
        names = rng.sample(r.NAMES, N)
        shifts = [0, *rng.sample(range(1, N), 3)]
        groups = [tuple(names[(i + v) % N] for v in shifts) for i in range(N)]
        if len({frozenset(row) for row in groups} - used) == N:
            return groups
    raise ValueError("No disjoint role assignments")


def variants(rng, people):
    for _ in range(1000):
        subsets = rng.sample(list(itertools.combinations(people, 2)), 4)
        signs = rng.sample([False, False, True, True], 4)
        clauses = list(zip(signs, subsets, strict=True))
        if counts(people, clauses) == dict(zip(people, (1, 3, 2, 2), strict=True)):
            break
    else:
        raise ValueError("Could not form paired clues")
    opposite = [
        (not neg, tuple(p for p in people if p not in group)) for neg, group in clauses
    ]
    i = rng.randrange(4)
    (j,) = [j for j, neg in enumerate(signs) if j != i and neg == signs[i]]
    moved = rng.choice([p for p in subsets[i] if p not in subsets[j]])
    changed = list(clauses)
    changed[i] = signs[i], tuple(p for p in subsets[i] if p != moved)
    changed[j] = signs[j], (*subsets[j], moved)
    return clauses, opposite, changed


def render(people, clauses, polarity, three):
    head = f"One of {', '.join(people)} holds a key. "
    rule = (
        "Exactly three of these four statements are true. "
        if three
        else "Exactly one of these four statements is true. "
    )
    lines = []
    for neg, group in clauses:
        listed = sorted(group, key=people.index)
        content = listed[0] if len(listed) == 1 else f"one of [{', '.join(listed)}]"
        lines.append(
            "The holder is " + ("not " if neg != polarity else "") + content + "."
        )
    return head + rule + " ".join(lines) + " Who holds it? Give only the name."


def build():
    rng = random.Random(SEED)
    groups = people_groups(rng)
    positions = rng.sample(list(itertools.permutations(range(4), 2)), N)
    qs = []
    for i, (roles, (a, b)) in enumerate(zip(groups, positions, strict=True)):
        order = [None] * 4
        order[a], order[b] = roles[:2]
        rest = iter(roles[2:])
        people = [v or next(rest) for v in order]
        variants_by_name = variants(rng, roles)
        for kind, clauses in zip(FORMS, variants_by_name, strict=True):
            for flip, three in itertools.product((0, 1), repeat=2):
                text = render(people, clauses, flip, three)
                total, winner = solve(text)
                expected = [3, 1, 2, 2] if flip else [1, 3, 2, 2]
                if (
                    total != dict(zip(roles, expected, strict=True))
                    or winner != roles[three ^ flip]
                ):
                    raise ValueError("Incorrect invariant")
                qs.append(
                    Case(f"structure-{i}-{kind}-{flip}-{three}", "logic", text, winner)
                )
    if len({q.prompt for q in qs}) != 12 * N or any(
        Counter(q.answer for q in qs[offset::12]) != Counter(r.NAMES)
        for offset in range(12)
    ):
        raise ValueError("Unbalanced panel")
    return tuple(qs)


@lru_cache(maxsize=1)
def questions():
    qs = build()
    if digest(qs) != CASES:
        raise ValueError("Changed structure questions")
    return qs


def requests():
    return r.live.pr.prompts(questions(), [])


def tokenize(prompts=None):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        r.live.LAB / r.live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    return r.live.pr.tokenize(tok, requests() if prompts is None else prompts)


def verified(ids):
    prompts = requests()
    if digest((prompts, ids)) != TOKENS:
        raise ValueError("Structure tokenization changed")
    return {
        b: dict(zip(prompts, ids[mode], strict=True))
        for b, mode in ((SHORT, "direct"), (LONG, "deliberating"))
    }


def marker(k, budget):
    if k not in (*FILES, *r.REFITS) or budget not in (SHORT, LONG):
        raise ValueError("Unknown transfer arm")
    return ROOT / str(budget) / (k + ".json")


def plan(k, budget, panel=None):
    panel = panel or sys.modules[__name__]
    panel.marker(k, budget)
    inputs = panel.verified(read(panel.INPUTS))[budget]
    cfg = r.z.spec(k)
    if budget == SHORT:
        cfg.update(mode="direct", budget=SHORT, controller=[])
    if cfg["budget"] != budget:
        raise ValueError("Unexpected decode budget")
    return {
        **cfg,
        "cases": panel.CASES,
        "layouts": digest((r.live.GAME, [])),
        "inputs": digest((panel.requests(), [inputs[p] for p in panel.requests()])),
        "structure": 1,
    }


def checked(k, budget, panel=None):
    panel = panel or sys.modules[__name__]
    data = read(panel.marker(k, budget))
    cfg = plan(k, budget, panel)
    if budget == SHORT:
        return direct.validate(data, cfg, panel.questions())
    hits, _, _ = r.live.check_panel(data, cfg, panel.questions(), [])
    return data, hits


def run(k, budget, panel=None):
    panel = panel or sys.modules[__name__]
    ids = panel.verified(read(panel.INPUTS))
    path = panel.marker(k, budget)
    path.parent.mkdir(parents=True, exist_ok=True)
    if budget == LONG:
        long_plan = plan(k, LONG, panel)
        inputs = (panel.questions(), [], ids[LONG])
        r.live.verify_panel_inputs(long_plan, inputs)
    ref = k == "teacher"
    if ref:
        from teach_large import LargeTeacher

        if budget != LONG:
            raise ValueError("Use one teacher load for both budgets")
        teacher = LargeTeacher(context=1536, memory_fraction=0.695)
    if budget == SHORT or ref:
        out = panel.marker(k, SHORT)
        if not out.exists():
            cfg = plan(k, SHORT, panel)
            if ref:
                teacher.thinking = False
                data = direct.collect(k, teacher, panel.questions(), cfg["batch"])
            else:
                data = direct.student(
                    k, cfg, panel.questions(), token_ids=ids[SHORT], output=out
                )
            data["plan"] = cfg
            data["checksum"] = digest(data)
            direct.validate(data, plan(k, SHORT, panel), panel.questions())
            write(out, data)
        print(k, SHORT, sum(checked(k, SHORT, panel)[1].values()), flush=True)
    if budget == LONG:
        args = {}
        if ref:
            args["teacher_engine"] = teacher
        else:
            args["model_path"] = (
                f.t.b.o.path(f.t.b.SOURCE) if k == r.INTACT else f.t.path(k)
            )
        r.live.run_plan(path, long_plan, panel_inputs=inputs, **args)
        checked(k, LONG, panel)


def prepare():
    from campaign import Work

    return Work(
        "rule-structure-inputs",
        INPUTS,
        ("./torch-run", "rule_structure.py", "inputs"),
        (r.INPUTS, f.DONE),
    )


def job(k, budget):
    from campaign import Work

    deps = [INPUTS]
    if k == "teacher":
        if budget != LONG:
            raise ValueError("Combined teacher job required")
        cmd = ("./vllm-run", "memory_watch.py")
    else:
        cmd = ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
        deps.append(direct.marker(k))
        if budget == LONG:
            deps.extend((marker(k, SHORT), marker("teacher", LONG)))
    return Work(
        f"rule-structure-{budget}-{k}",
        marker(k, budget),
        (*cmd, "rule_structure.py", k, str(budget)),
        tuple(deps),
    )


def early():
    yield prepare()
    for k in FILES:
        if k != "teacher":
            yield job(k, SHORT)
    yield job("teacher", LONG)


def matched():
    for k in (r.BASE, f.BOTH):
        yield job(k, LONG)


def repeat():
    for k in FILES:
        if k not in ("teacher", r.BASE, f.BOTH):
            yield job(k, LONG)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=("inputs", *FILES, *r.REFITS))
    p.add_argument("budget", nargs="?", choices=(SHORT, LONG), type=int)
    args = p.parse_args()
    if args.role == "inputs":
        ids = tokenize()
        verified(ids)
        write(INPUTS, ids)
    else:
        run(args.role, args.budget)
