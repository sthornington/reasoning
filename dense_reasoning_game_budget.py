"""Compare fixed direct scans followed by deliberation using identical earned prompts."""

import sys
from functools import cache
from pathlib import Path
from time import monotonic

import dense_reasoning_binding_transfer as transfer
from binding_portable import checksum
from width_study import read

g, t, k = transfer.g, transfer.t, transfer.k
b, q, ref = g.b, g.q, g.b.ref
SCRIPT = Path(__file__)
ROOT = transfer.ROOT / "budgets"
FIRST, SECOND = "familiar", "unfamiliar"
PANELS = (FIRST, SECOND, *transfer.SETS)


def game(key):
    if key == FIRST:
        return g
    if key == SECOND:
        return t.fresh.game()
    return transfer.game(key)


def marker(key):
    if key not in PANELS:
        raise ValueError("Unknown panel")
    return ROOT / (key + ".json")


def plan(cases, opening, long_opening, long_answers):
    """Select only by whether the prompt was already measured, never by success."""
    earned = q.advance(cases, opening)
    previous = dict(zip(q.advance(cases, long_opening), long_answers, strict=True))
    if len(set(earned)) != len(earned):
        raise ValueError("Duplicate history")
    return earned, previous


@cache
def tasks(key):
    unit = game(key)
    unit.checked(g.TEACHER)
    all_turns, missing = [], []
    for pair in unit.parts():
        trial = unit.trial(g.TEACHER, *pair)
        _, scans, _, _ = trial.checked(g.DIRECT)
        _, earlier, answers, _ = trial.checked(g.LONG)
        cases = unit.cases(*pair)
        earned, previous = plan(cases, scans, earlier, answers)
        missing.extend(prompt for prompt in earned if prompt not in previous)
        all_turns.append((pair, cases, scans, earned, previous))
    if len(set(missing)) != len(missing) or (key == FIRST and len(missing) != 80):
        raise ValueError("Unexpected missing exit inventory")
    return all_turns, missing


@cache
def config(key):
    unit = game(key)
    _, missing = tasks(key)
    return {
        "script": checksum(SCRIPT),
        "panel": key,
        "paired": read(unit.marker(g.TEACHER))["digest"],
        "policies": [ref.limit(g.DIRECT), ref.limit(g.LONG)],
        "batch": ref.BATCH,
        "extra": b.digest(missing),
    }


def validation(key, doc, complete):
    prompts = tasks(key)[1]
    values = ref.replies(doc["turns"], prompts, ref.limit(g.LONG), complete)
    if (
        len(doc["times"]) != (len(values) + ref.BATCH - 1) // ref.BATCH
        or not all(0 < x < 7200 for x in doc["times"])
        or (len(values) < len(prompts) and len(values) % ref.BATCH)
    ):
        raise ValueError("Incomplete teacher timing")
    return dict(zip(prompts[: len(values)], values, strict=True))


@cache
def checked(key, file=None):
    doc = ref.STORE.load(file or marker(key), config(key))
    supplied = validation(key, doc, True)
    result = {}
    used = set()
    for pair, cases, opening, earned, previous in tasks(key)[0]:
        answers = []
        for request in earned:
            if request in previous:
                answers.append(previous[request])
            else:
                answers.append(supplied[request])
                used.add(request)
        result[pair] = (q.score(cases, opening, answers), opening, answers)
    if used != set(supplied) or len(result) != len(g.parts()):
        raise ValueError("Extra or missing answer")
    return result


def complete(key, model):
    dest = marker(key)
    if dest.exists():
        return checked(key)
    cfg = config(key)
    prompts = tasks(key)[1]
    dest.parent.mkdir(exist_ok=True, parents=True)
    partial = dest.with_suffix(".partial")

    def verify(file):
        doc = ref.STORE.load(file, cfg)
        validation(key, doc, False)
        return doc

    doc = verify(partial) if partial.exists() else {"turns": [], "times": []}
    model.thinking = True
    for j in range(len(doc["turns"]), len(prompts), ref.BATCH):
        batch = prompts[j : j + ref.BATCH]
        start = monotonic()
        answers = model.generate(batch, ref.limit(g.LONG))
        doc["times"].append(monotonic() - start)
        doc["turns"].extend(
            [
                [ref.digest(prompt), *answer]
                for prompt, answer in zip(batch, answers, strict=True)
            ]
        )
        ref.STORE.save(partial, cfg, doc, verify)
        print(
            "Verified newly earned exits",
            key,
            len(doc["turns"]),
            len(prompts),
            flush=True,
        )
    ref.STORE.save(dest, cfg, doc, lambda path: checked(key, path))
    return checked(key)


def jobs():
    from campaign import Work

    for index, key in enumerate(PANELS):
        keys = PANELS[1:] if index == 1 else (key,)
        yield Work(
            "reasoning-binding-budget-" + key,
            marker(key),
            ("./vllm-run", "memory_watch.py", SCRIPT.name, *keys),
            tuple(game(k).marker(g.TEACHER) for k in keys),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        remaining = [key for key in sys.argv[1:] if not marker(key).exists()]
        if remaining:
            model = ref.teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
            for key in remaining:
                complete(key, model)
        for key in sys.argv[1:]:
            checked(key)
        print("Verified direct scanner with deliberating exits")
