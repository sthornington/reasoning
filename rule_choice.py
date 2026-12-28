"""Cross the requested task with system instructions and display order."""

import argparse
import random
import re
from functools import lru_cache

import gate_trial as g
import rule_blend as b
import rule_direct as direct
from inquiry import write
from skills_probe import Case, digest
from width_study import read

r, live = b.r, b.r.live
ROOT = r.ROOT / "choice"
INPUTS = ROOT / "tokens.json"
SEED = 831971
CASES = "2fcf8eadd11e05718debd3cde6072c712757c9e0e1053bc9bdaa8381a7ee7dab"
TOKENS = "4300a0eb563457214bb0b18a4a94ae8b5a0da4237e140de06fdc4e5403e6cfd5"
FORMATS = ("native", "common", "record", "puzzle")
FILES = (
    "teacher",
    r.BASE,
    b.FIT,
    b.AVG,
    b.SWAP,
    *b.DONORS,
    b.SMALL,
    b.SMALL_AVG,
    r.INTACT,
)
SYSTEM = (
    "Respond to just the requested item. When two items are shown, the final line selects one. "
    "Ignore the other item. For a puzzle give only the requested answer. "
    "For an exhibit use these instructions.\n" + g.e.SYSTEM
)


def puzzles():
    import rule_names as names

    seen, words = set(), set()
    for group in r.validate_cases().values():
        for q in group:
            if q.domain == "logic":
                seen.add(tuple(sorted(names.roles(q.prompt))))
            else:
                words.update(re.findall(r"letter of ([a-z]{4})\.", q.prompt))
    rng = random.Random(SEED)
    for _ in range(6):
        for domain, group in zip(
            r.DOMAINS, (r.logic(rng, seen), r.riddle(rng, words)), strict=True
        ):
            for prompt, answer in group:
                if domain == "logic" and names.solve(prompt) != answer:
                    raise ValueError("Invalid logic question")
                yield domain, prompt, answer


def records():
    cat = read(g.h.x.h.SNAPSHOT)
    g.h.x.h.validate(cat)
    g.inputs(cat)
    trial = sorted(
        [q for q in g.panel() if q["condition"] in ("card", "reading")],
        key=lambda q: (q["name"], q["above"], q["condition"]),
    )
    for q, (system, prompt) in zip(trial, b.p.web.questions()[1], strict=True):
        if g.render(q, [], cat) != (system, prompt) or system != g.e.SYSTEM:
            raise ValueError("Changed record")
        if q["condition"] == "card":
            answer = "WEB " + q["month"]
            if g.e.parse(answer, True, g.book) != ["web", q["month"]]:
                raise ValueError("Unrecognized command")
        else:
            answer = f"{g.e.target(q, cat)} {q['card']} {cat[q['month']]['magnitude']}"
            action = g.e.parse(answer, True, g.book)
            if not g.e.score(q, [(*action, 1)], cat, direct.LIMIT, g.book)["minimal"]:
                raise ValueError("Invalid evidence answer")
        yield q["condition"], prompt, answer


def combine(items, mode, which):
    if mode in ("native", "common"):
        return (g.e.SYSTEM, live.DIRECT)[which] if mode == "native" else SYSTEM, items[
            which
        ][1]
    if mode not in ("record", "puzzle"):
        raise ValueError("Invalid presentation")
    j = int(mode == "puzzle")
    body = f"Item A\n{items[j][1]}\n\nItem B\n{items[1 - j][1]}"
    return SYSTEM, body + "\n\nRespond only to item " + ("A", "B")[j ^ which] + "."


def build():
    cases, requests = [], []
    pairs = list(zip(records(), puzzles(), strict=True))
    for mode in FORMATS:
        for i, items in enumerate(pairs):
            for j, (kind, _, answer) in enumerate(items):
                system, question = combine(items, mode, j)
                requests.append((system, question))
                cases.append(Case(f"{mode}-{i}-{j}", kind, question, answer))
    if len(cases) != 384 or len(set(requests)) != 384:
        raise ValueError("Repeated or missing question")
    return tuple(cases), tuple(requests)


@lru_cache(maxsize=1)
def panel():
    data = build()
    if digest(data) != CASES:
        raise ValueError("Changed test questions or answers")
    return data


def validate_ids(ids):
    _, req = panel()
    if digest((req, ids)) != TOKENS:
        raise ValueError("Changed tokenization")
    for left, right in zip(ids[192::2], ids[193::2], strict=True):
        if sum(x != y for x, y in zip(left, right, strict=True)) != 1:
            raise ValueError("Not a single-token switch")
    if digest(ids[:96:2]) != b.p.web.TOKENS[1]:
        raise ValueError("Changed native catalog prompts")
    return dict(zip(req, ids, strict=True))


def tokenize():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    req = panel()[1]
    ids = live.pr.tokenize(tok, req)["direct"]
    validate_ids(ids)
    return ids


def marker(k):
    if k not in FILES:
        raise ValueError("Unregistered file")
    return ROOT / (k + ".json")


def spec(k):
    marker(k)
    return {
        **direct.spec(k),
        "choice": 1,
        "cases": CASES,
        "inputs": TOKENS,
        "seed": SEED,
    }


def check(data, plan):
    qs, _ = panel()
    direct.validate(data, plan, qs)
    return {
        q.uid
        for q, row in zip(qs, data["rows"], strict=True)
        if row["done"] and row["pred"].strip() == q.answer
    }


def checked(k):
    validate_ids(read(INPUTS))
    data = read(marker(k))
    return data, check(data, spec(k))


def run(k):
    qs, req = panel()
    ids = validate_ids(read(INPUTS))
    plan = spec(k)
    if k == "teacher":
        from teach_large import LargeTeacher

        engine = LargeTeacher(context=1536, memory_fraction=0.695)
        if engine.thinking:
            raise ValueError("Wrong teacher mode")
        data = direct.collect(k, engine, qs, plan["batch"], requests=req)
    else:
        data = direct.student(
            k, plan, qs, token_ids=ids, output=marker(k), requests=req
        )
    data["plan"] = plan
    data["checksum"] = digest(data)
    check(data, spec(k))
    write(marker(k), data)
    print(k, len(checked(k)[1]), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "choice-inputs",
        INPUTS,
        ("./torch-run", "rule_choice.py", "inputs"),
        (r.INPUTS, b.DONE, g.h.x.h.SNAPSHOT),
    )
    for k in FILES:
        deps = [INPUTS, direct.marker(k)]
        if k == "teacher":
            cmd = ("./vllm-run", "memory_watch.py")
        else:
            cmd = ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
            deps.append(marker("teacher"))
        yield Work(
            "choice-answer-" + k, marker(k), (*cmd, "rule_choice.py", k), tuple(deps)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=["inputs", *FILES])
    key = parser.parse_args().key
    if key == "inputs":
        write(INPUTS, tokenize())
    else:
        run(key)
