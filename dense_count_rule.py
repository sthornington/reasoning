"""Private matched truth-count problems and an independently verified 120B run."""

import itertools
import math
import random
import secrets
import sys
from collections import Counter
from functools import cache, lru_cache
from pathlib import Path
from typing import NamedTuple

import dense_partial as t
import dense_value_probe as earlier
import logic_groups as g
from binding_portable import checksum
from skills_probe import digest
from width_study import read

live, c, p = t.live, t.c, t.p
ROOT = t.ROOT / "rule"
SEAL, INPUTS, TEACHER = (
    ROOT / name for name in ("sealed.json", "inputs.json", "teacher.json")
)
TIED, FOUR = CLASSES = ("middle-tie", "four-distinct")
COUNTS = (1, 3)


class Question(NamedTuple):
    uid: str
    domain: str
    prompt: str
    answer: str
    names: tuple
    scores: tuple
    required: int


def negate(signs):
    return tuple((group, not sign) for group, sign in signs)


def identity(signs):
    return min(g.signature(signs), g.signature(negate(signs)))


@cache
def shapes():
    pool = [group for n in (1, 2, 3) for group in itertools.combinations(range(4), n)]
    families = {domain: set() for domain in CLASSES}
    for groups in itertools.combinations(pool, 4):
        for signs in itertools.product((True, False), repeat=4):
            clauses = tuple(zip(groups, signs, strict=True))
            counts = tuple(sorted(g.counts(clauses)))
            if counts == (1, 2, 2, 3):
                key = TIED
            elif counts in ((1, 2, 3, 4), (0, 1, 2, 3)):
                key = FOUR
            else:
                continue
            families[key].add(identity(clauses))
    if [len(families[k]) for k in CLASSES] != [44, 28]:
        raise ValueError("Unexpected structural coverage")
    return {k: tuple(sorted(items)) for k, items in families.items()}


def render(names, clauses, required):
    rule = {1: "one", 3: "three"}[required]
    prefix = f"One of {', '.join(names)} holds a key. Exactly {rule} of these four statements must be true."
    body = "".join(
        f" The holder is {'not ' if neg else ''}one of [{', '.join(names[j] for j in group)}]."
        for group, neg in clauses
    )
    return prefix + body


def validate(questions):
    if (
        len(questions) != 224
        or len({q.uid for q in questions}) != 224
        or len({q.prompt for q in questions}) != 224
    ):
        raise ValueError("Wrong sample size")
    buckets = Counter()
    for offset in range(0, len(questions), 4):
        a, b, c, d = questions[offset : offset + 4]
        group = questions[offset : offset + 4]
        if (
            len(set(a.names)) != 4
            or a.answer != d.answer
            or b.answer != c.answer
            or a.answer == b.answer
            or any(
                v.names != a.names
                or v.domain != a.domain
                or v.uid.rsplit("-", 2)[0] != a.uid.rsplit("-", 2)[0]
                for v in group
            )
            or a.scores != b.scores
            or c.scores != d.scores
            or tuple(4 - x for x in a.scores) != c.scores
            or tuple(q.required for q in group) != COUNTS * 2
        ):
            raise ValueError("Broken polarity square")
        if (
            a.domain == TIED
            and sorted(a.scores) != [1, 2, 2, 3]
            or a.domain == FOUR
            and sorted(a.scores) not in ([0, 1, 2, 3], [1, 2, 3, 4])
        ):
            raise ValueError("Wrong class")
        for q in group:
            if (
                q.scores.count(q.required) != 1
                or q.names[q.scores.index(q.required)] != q.answer
            ):
                raise ValueError("Invalid answer")
        for left, right in ((a, b), (c, d)):
            if left.prompt.replace("Exactly one", "Exactly three") != right.prompt:
                raise ValueError("Additional wording change")
        for q in (a, b):
            buckets[(q.domain, q.required, q.names.index(q.answer))] += 1
    if len(buckets) != 16 or set(buckets.values()) != {7}:
        raise ValueError("Unbalanced winners")


@lru_cache(maxsize=8)
def generate(seed):
    rng = random.Random(seed)
    result = []
    for key in CLASSES:
        chosen = rng.sample(shapes()[key], 28)
        slots = list(itertools.permutations(range(4), 2)) * 2
        offset = rng.choice((1, 2, 3))
        slots.extend((i, (i + offset) % 4) for i in range(4))
        rng.shuffle(slots)
        for clauses, (slot, other) in zip(chosen, slots, strict=True):
            if rng.randrange(2):
                clauses = negate(clauses)
            values = g.counts(clauses)
            perm = rng.choice(
                [
                    p
                    for p in g.ORDERS
                    if p[values.index(1)] == slot and p[values.index(3)] == other
                ]
            )
            order = list(g.rename(clauses, perm))
            rng.shuffle(order)
            names = tuple(rng.sample(t.gen.NAMES, 4))
            for flip, wording in enumerate((order, negate(order))):
                scores = g.counts(wording)
                for need in COUNTS:
                    result.append(
                        Question(
                            f"g{len(result) // 4:02d}-{flip}-{need}",
                            key,
                            render(names, wording, need),
                            names[scores.index(need)],
                            names,
                            scores,
                            need,
                        )
                    )
    validate(result)
    return result


def registered(seed):
    qs = generate(seed)
    prior = (
        set(t.f.excluded())
        | {q.prompt for q in t.f.dataset()[0][0]}
        | {q.prompt for q in t.study()[0]}
    )
    prior.update(q.prompt for q in earlier.examples(read(earlier.INPUTS)["seeds"]))
    if any(q.prompt in prior for q in qs):
        raise ValueError("Reused question")
    return {
        "seed": seed,
        "driver": checksum(Path(__file__)),
        "geometry": checksum(Path(g.__file__)),
        "cases": digest(qs),
        "models": {
            name: {
                k: v
                for k, v in read(t.f.reference(name, t.ARM))["config"].items()
                if k in ("model", "adapter")
            }
            for name in (t.K, t.f.LAYOUTS[-1])
        },
        "teacher": live.spec("teacher", "ordinary")["model"],
        "native": p.built(),
        "budget": live.BUDGET,
    }


def lock(file=SEAL):
    doc = read(file)
    if (
        doc["data"] != registered(doc["data"]["seed"])
        or digest(doc["data"]) != doc["digest"]
    ):
        raise ValueError("Registration drift")
    return doc


def study(file=INPUTS):
    doc = lock()
    qs = generate(doc["data"]["seed"])
    ids = c.load(file, {"seal": doc["digest"]})
    if (
        len(ids) != 224
        or len(set(map(tuple, ids))) != 224
        or any(not 0 < len(x) < 768 or x[-1] != 34 for x in ids)
    ):
        raise ValueError("Invalid prompts")
    for a, b in zip(ids[::2], ids[1::2], strict=True):
        if len(a) != len(b) or sum(u != v for u, v in zip(a, b, strict=True)) != 1:
            raise ValueError("Rule must differ by exactly one token")
    return qs, ids, doc


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    if not SEAL.exists():
        cfg = registered(secrets.randbits(48))
        temp = SEAL.with_suffix(".pending")
        t.f.write(temp, {"data": cfg, "digest": digest(cfg)})
        lock(temp)
        temp.replace(SEAL)
    spec = lock()
    if not INPUTS.exists():
        qs = generate(spec["data"]["seed"])
        prompt = live.pr.prompts(qs, [])
        token = t.f.h.repeat.tokenize((qs, []))
        if token["digest"] != digest((prompt, token["ids"])):
            raise ValueError("Changed tokenization")
        table = dict(zip(prompt, token["ids"], strict=True))
        ids = [table[live.DIRECT, q.prompt] for q in qs]
        c.save(INPUTS, {"seal": spec["digest"]}, ids, study)
    qs, ids, _ = study()
    print(
        "Verified count-change pairs",
        len(qs) // 2,
        "max input",
        max(map(len, ids)),
        flush=True,
    )


def plan(panel):
    qs, _, spec = panel
    cfg = live.spec("teacher", "ordinary")
    if (
        cfg["model"] != spec["data"]["teacher"]
        or cfg["batch"] != 24
        or cfg["budget"] != 768
    ):
        raise ValueError("Teacher budget changed")
    return {
        **cfg,
        "cases": digest(qs),
        "inputs": read(INPUTS)["digest"],
        "layouts": digest([]),
        "seal": spec["digest"],
    }


def validate_rows(qs, rows, calls):
    if len(qs) != len(rows) or len(qs) > 224:
        raise ValueError("Wrong response count")
    flat = []
    for seconds, group in calls:
        if not 0 < seconds < math.inf or not 0 < len(group) <= 24:
            raise ValueError("Invalid teacher call")
        flat.extend(group)
    for q, (uid, text, n, done), (length, mode) in zip(qs, rows, flat, strict=True):
        if (
            q.uid != uid
            or type(done) is not bool
            or not isinstance(text, str)
            or (not done and text)
            or n != length
            or not 0 < n <= 768
            or mode != "native"
        ):
            raise ValueError("Wrong teacher reply")
    return [answer.casefold() if done else "" for _, answer, _, done in rows]


def teacher(panel=None, file=TEACHER):
    study_data = panel or study()
    doc = c.load(file, plan(study_data))
    return validate_rows(study_data[0], doc["rows"], doc["calls"])


def evaluate():
    panel = study()
    if TEACHER.exists():
        return teacher(panel)
    qs = panel[0]
    cfg = plan(panel)
    tmp = TEACHER.with_suffix(".progress")
    data = c.load(tmp, cfg) if tmp.exists() else {"rows": [], "calls": []}
    n = len(data["rows"])
    validate_rows(qs[:n], data["rows"], data["calls"])
    if n < 224 and n % 24:
        raise ValueError("Incomplete teacher batch")
    if n < 224:
        with live.runner(cfg) as batch:
            runner = live.Timed(batch, 24, data["calls"])
            for i in range(n, 224, 24):
                current = qs[i : i + 24]
                assigned = runner.generate(
                    [(live.DIRECT, q.prompt) for q in current], 768
                )
                for q, (text, length, done) in zip(current, assigned, strict=True):
                    data["rows"].append(
                        [q.uid, text.strip() if done else "", length, done]
                    )
                c.save(tmp, cfg, data, lambda file: c.load(file, cfg))
                print("Recorded count questions", len(data["rows"]), flush=True)
    teacher(study(), tmp)
    tmp.replace(TEACHER)
    print("Verified teacher panel", len(qs), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "count-rule-prepare",
        INPUTS,
        ("./torch-run", "dense_count_rule.py", "prepare"),
        (t.INPUTS, earlier.INPUTS, p.READY),
    )
    yield Work(
        "count-rule-120b",
        TEACHER,
        ("./vllm-run", "memory_watch.py", "dense_count_rule.py", "teacher"),
        (INPUTS, SEAL, t.TEACHER),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"prepare": prepare, "teacher": evaluate}[sys.argv[1]]()
