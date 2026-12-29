"""Unseen assignments for the frozen token projection with a separate teacher run."""

import sys
from functools import lru_cache

import rule_covary_trial as trial
import rule_sixth as prior
from inquiry import write
from skills_probe import digest

ROOT = trial.ROOT / "live"
INPUTS = ROOT / "questions.json"
SEED = 641702
CASES = "3a1de456bca84da202f4a48817cabd6d650fe3e0312675723c6c2918d16a1eb0"
TOKENS = "d7a38fbc00e4ca8dd33470d3fb78e5d3a12f4fc96c2e5ef9ab71a59d93390583"


@lru_cache(maxsize=1)
def questions():
    base = prior.prior
    exclude = tuple(
        q for group in (*base.t.PANELS.values(), base, prior) for q in group.questions()
    )
    qs = base.w.build(seed=SEED, exclude=exclude, prefix="seventh")
    if digest(qs) != CASES or len(qs) != 144:
        raise ValueError("Different assignments")
    return qs


def requests():
    return prior.prior.w.r.live.pr.prompts(questions(), [])


def verified(ids):
    req = requests()
    if digest((req, ids)) != TOKENS:
        raise ValueError("Different seventh prompts")
    return {
        b: dict(zip(req, ids[tag], strict=True))
        for b, tag in ((24, "direct"), (768, "deliberating"))
    }


def marker(k, budget):
    if k != "teacher" or budget not in (24, 768):
        raise ValueError("Unsupported reference")
    return ROOT / str(budget) / "teacher.json"


def job(k):
    from campaign import Work

    if k == "inputs":
        return Work(
            "rule-seventh-inputs",
            INPUTS,
            ("./torch-run", "rule_seventh.py", k),
            (trial.DONE,),
        )
    return Work(
        "rule-seventh-teacher",
        marker(k, 768),
        (*prior.job("teacher").command[:-2], "rule_seventh.py", k),
        (INPUTS, trial.DONE),
    )


def checked(k, budget):
    return prior.prior.s.checked(k, budget, sys.modules[__name__])[0]


def run(k):
    if k == "inputs":
        ids = prior.prior.s.tokenize(requests())
        prior.prior.ordered_examples(verified(ids), questions(), 768)
        write(INPUTS, ids)
    elif k == "teacher":
        prior.prior.s.run(k, 768, sys.modules[__name__])
    else:
        raise ValueError("Unknown reference")


if __name__ == "__main__":
    run(sys.argv[1])
