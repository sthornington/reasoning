"""Unseen name sets with partial meaning-preserving rewrites and clause permutations."""

import argparse
import itertools
import random
import sys
from collections import Counter
from functools import lru_cache

import rule_structure as s
from inquiry import write
from skills_probe import Case, digest

r = s.r
FILES = (r.BASE, s.f.BOTH, *r.REFITS, r.INTACT, "teacher")
ROOT = r.ROOT / "rewrite"
INPUTS = ROOT / "inputs.json"
SEED = 821140
FORMS = ("Original", "Partial", "Reordered")
CASES = "c299aeb505d5fe0b607a973d5cc3b6ccecdfcebfe706f915877875bf126c50ea"
TOKENS = "dbd9c381ac7c502090d981dd019bb2da170ead088cdb3f15a342a2dd1d00bb0d"


def build(*, seed=SEED, exclude=(), prefix="rewrite"):
    rng = random.Random(seed)
    forbidden = {frozenset(s.f.names.roles(q.prompt)) for q in s.questions()}
    forbidden.update(frozenset(s.f.names.roles(q.prompt)) for q in exclude)
    for _ in range(100):
        groups = s.people_groups(rng)
        if not {frozenset(g) for g in groups} & forbidden:
            break
    else:
        raise ValueError("Overlapping name groups")
    positions = rng.sample(list(itertools.permutations(range(4), 2)), s.N)
    tests = []
    for i, (roles, (a, b)) in enumerate(zip(groups, positions, strict=True)):
        people = [None] * 4
        people[a], people[b] = roles[:2]
        neutral = iter(roles[2:])
        people = [name or next(neutral) for name in people]
        original, opposite, _ = s.variants(rng, roles)
        partial = [
            opposite[j] if v[0] == bool(i % 2) else v for j, v in enumerate(original)
        ]
        if (
            len({frozenset(row) for _, row in partial}) != 4
            or len({v[0] for v in partial}) != 1
        ):
            raise ValueError("Unexpected partial structure")
        perm = rng.choice(
            [
                p
                for p in itertools.permutations(range(4))
                if all(j != k for j, k in enumerate(p))
            ]
        )
        reordered = [partial[j] for j in perm]
        for kind, clauses in zip(FORMS, (original, partial, reordered), strict=True):
            for flip, three in itertools.product((0, 1), repeat=2):
                text = s.render(people, clauses, flip, three)
                total, answer = s.solve(text)
                expected = [3, 1, 2, 2] if flip else [1, 3, 2, 2]
                if (
                    total != dict(zip(roles, expected, strict=True))
                    or answer != roles[flip ^ three]
                ):
                    raise ValueError("Invalid alternate form")
                tests.append(
                    Case(f"{prefix}-{i}-{kind}-{flip}-{three}", "logic", text, answer)
                )
    if len({q.prompt for q in tests}) != s.N * 12 or any(
        Counter(q.answer for q in tests[j::12]) != Counter(r.NAMES) for j in range(12)
    ):
        raise ValueError("Unbalanced forms")
    return tuple(tests)


@lru_cache(maxsize=1)
def questions():
    qs = build()
    if digest(qs) != CASES:
        raise ValueError("Changed rewrite questions")
    return qs


def requests():
    return r.live.pr.prompts(questions(), [])


def tokenize():
    return s.tokenize(requests())


def verified(ids):
    prompts = requests()
    if digest((prompts, ids)) != TOKENS:
        raise ValueError("Changed rewrite input")
    return {
        b: dict(zip(prompts, ids[tag], strict=True))
        for b, tag in ((s.SHORT, "direct"), (s.LONG, "deliberating"))
    }


def marker(k, budget):
    if k not in FILES or budget not in (s.SHORT, s.LONG):
        raise ValueError("Unknown model or budget")
    return ROOT / str(budget) / (k + ".json")


def checked(k, budget):
    return s.checked(k, budget, sys.modules[__name__])


def prepare():
    from campaign import Work

    return Work(
        "rule-rewrite-inputs",
        INPUTS,
        ("./torch-run", "rule_rewrite.py", "inputs"),
        (s.INPUTS,),
    )


def job(k, budget):
    from campaign import Work

    deps = [INPUTS]
    if k == "teacher":
        if budget != s.LONG:
            raise ValueError("Single teacher load")
        cmd = ("./vllm-run", "memory_watch.py")
    else:
        cmd = ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
        deps.append(s.marker(k, s.SHORT))
        if budget == s.LONG:
            deps.extend([marker(k, s.SHORT), marker("teacher", s.LONG)])
    return Work(
        f"rule-rewrite-{budget}-{k}",
        marker(k, budget),
        (*cmd, "rule_rewrite.py", k, str(budget)),
        tuple(deps),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=("inputs", *FILES))
    cli.add_argument("budget", nargs="?", type=int, choices=(s.SHORT, s.LONG))
    args = cli.parse_args()
    if args.role == "inputs":
        tokens = tokenize()
        verified(tokens)
        write(INPUTS, tokens)
    else:
        s.run(args.role, args.budget, sys.modules[__name__])
