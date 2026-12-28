"""Permute the four identifiers while keeping every logical role fixed."""

import argparse
import itertools
import re
from collections import Counter
from fractions import Fraction
from functools import lru_cache

import rule_direct as direct
import rule_split as split
from inquiry import write
from skills_probe import Case, digest
from width_study import read

r = direct.r
ROOT = r.ROOT / "names"
INPUTS = ROOT / "inputs.json"
FILES = (
    r.BASE,
    split.PARENT,
    r.INTACT,
    "rule-quiet",
    "rule-reversed",
    *r.REDUCED,
    *r.PHYSICAL,
    *r.BALANCE,
    *r.PROTECT,
    *r.MATCH,
    *r.BLEND,
)
WORD = re.compile(r"\b[A-Za-z]+\b")
CLAIM = re.compile(r"The holder is (not )?one of \[([A-Za-z]+), ([A-Za-z]+)\]\.")
CASES = "63931056f3dd650cd443057409134aa9090a4c84eef3e563f57f12d939b821d6"
TOKENS = "31d44c2a42b28245c5dd27ce34030feee5a7c09c66e1e28dc3cd34bab41699d4"


def roles(prompt):
    names = prompt.split(" holds a key.")[0].removeprefix("One of ").split(", ")
    if (
        len(set(names)) != len(names)
        or len(names) != 4
        or not set(names) <= set(r.NAMES)
    ):
        raise ValueError("Invalid candidate list")
    return names


def solve(text):
    candidates = roles(text)
    claims = CLAIM.findall(text)
    count = re.findall(r"Exactly (one|three) of these four statements", text)
    if (
        len(claims) != 4
        or len(count) != 1
        or any(
            a == b or a not in candidates or b not in candidates for _, a, b in claims
        )
    ):
        raise ValueError("Invalid clue change")
    wanted = 1 if count[0] == "one" else 3
    (winner,) = [
        v
        for v in candidates
        if sum((v in (a, b)) != bool(neg) for neg, a, b in claims) == wanted
    ]
    return winner


def build():
    original = r.validate_cases()["eval"]
    tests = list(original)
    for j, perm in enumerate(itertools.permutations(range(4))):
        if not j:
            continue
        for q in original:
            if q.domain != "logic":
                continue
            names = roles(q.prompt)
            mapping = {v: names[perm[i]] for i, v in enumerate(names)}
            text = WORD.sub(
                lambda x, mapping=mapping: mapping.get(x[0], x[0]), q.prompt
            )
            if solve(text) != mapping[q.answer] or roles(text) != [
                mapping[v] for v in names
            ]:
                raise ValueError("Changed answer after relabeling")
            tests.append(Case(f"{q.uid}-rename-{j}", q.domain, text, mapping[q.answer]))
    if len(tests) != 1200 or len({q.prompt for q in tests}) != len(tests):
        raise ValueError("Incomplete rotation")
    return tuple(tests)


@lru_cache(maxsize=1)
def questions():
    qs = build()
    if digest(qs) != CASES:
        raise ValueError("Changed permutations")
    return qs


def tokenize():
    from transformers import AutoTokenizer

    live = r.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    prompts = live.pr.prompts(questions(), [])
    return live.pr.tokenize(tok, prompts)["direct"]


def verified_tokens(ids):
    prompts = r.live.pr.prompts(questions(), [])
    if digest((prompts, ids)) != TOKENS:
        raise ValueError("Changed permutation tokens")
    table = dict(zip(prompts, ids, strict=True))
    if any(table[k] != v for k, v in r.cached("eval", "direct").items()):
        raise ValueError("Original prompts changed")
    return table


def training():
    cfg, pairs = split.f.configuration(split.PARENT)
    seen, won = Counter(), Counter()
    for pair in pairs:
        for uid, prompt, label in pair:
            if "-logic-" in uid:
                seen.update(roles(prompt))
                won[label.casefold()] += 1
    if set(seen) != set(r.NAMES) or sum(seen.values()) != 4 * sum(won.values()):
        raise ValueError("Incomplete label coverage")
    return cfg["pairs"], {n: Fraction(won[n.casefold()], seen[n]) for n in seen}


def marker(k):
    if k not in FILES:
        raise ValueError("Unsupported rotation")
    return ROOT / (k + ".json")


def spec(k):
    marker(k)
    return {**direct.spec(k), "inputs": TOKENS, "cases": CASES, "rotation": 1}


def verify(data, k):
    direct.validate(data, spec(k), questions())
    ref, _ = direct.checked(k)
    if data["rows"][: len(ref["rows"])] != ref["rows"]:
        raise ValueError("Original batch replay changed")


def checked(k):
    data = read(marker(k))
    verify(data, k)
    return data


def run(k):
    ids = verified_tokens(read(INPUTS))
    cfg = spec(k)
    data = direct.student(k, cfg, questions(), token_ids=ids, output=marker(k))
    data["plan"] = cfg
    data["checksum"] = digest(data)
    verify(data, k)
    write(marker(k), data)
    checked(k)
    print(k, "verified", len(data["rows"]), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "rule-rename-inputs",
        INPUTS,
        ("./torch-run", "rule_names.py", "inputs"),
        (r.INPUTS,),
    )
    for k in FILES:
        yield Work(
            "rule-rename-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "rule_names.py",
                k,
            ),
            (INPUTS, direct.marker(k)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=["inputs", *FILES])
    role = p.parse_args().role
    if role == "inputs":
        ids = tokenize()
        verified_tokens(ids)
        write(INPUTS, ids)
    else:
        run(role)
