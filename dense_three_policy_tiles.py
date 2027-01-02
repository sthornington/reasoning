"""Falsification of the single-quantity explanation for apparent arithmetic transfer."""

import random
import re
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_policy_common as c
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = c.ROOT / "tiles"
p, q, n = c.p, c.q, c.n
SEED = 880045
N = 24
TYPES = ("red", "blue", "threshold", "same yes", "switch", "same no")
WIDTH = 18 * N
RANGES = ((6, 8), (11, 13))
SIZE = 2 * WIDTH


def math_items(split):
    return [r for r in p.panel(split) if r.skill == q.MATH]


def quantities(r):
    x, y, u, t = map(int, re.findall(r"\d+", r.user))
    if r.target != q.answer(x + y - u >= t):
        raise ValueError("Wrong arithmetic")
    return x, y, u, t


def rule(u, cut):
    return q.answer(u <= cut)


def fit_cut():
    train = math_items(p.TRAIN)
    removed = [quantities(r)[2] for r in train]
    scores = {
        k: sum(rule(u, k) == r.target for u, r in zip(removed, train, strict=True))
        for k in range(max(removed) + 1)
    }
    return max(scores, key=scores.get)


def generate(rng):
    x, y = rng.sample(range(18, 62), 2)
    total = x + y
    low, high = (rng.randint(*bounds) for bounds in RANGES)
    out = []
    for kind in range(3):
        for u in (low, high):
            t = total - u
            d = rng.randint(1, 4)
            for delta in (-d, d):
                args = [x, y, u, t]
                args[(0, 1, 3)[kind]] += delta
                out.append(tuple(args))
    for d in (high + 2, 9, low - 2):
        out.extend((x, y, u, total - d) for u in (low, high))
    return out


def template(split, nums):
    example = math_items(split)[0]
    v = iter(nums)
    u = re.sub(r"\d+", lambda match: str(next(v)), example.user)
    return (example.system, u)


@cache
def rows():
    rng = random.Random(SEED)
    existing = {
        (r.system, r.user) for split in (p.TRAIN, *p.TEST) for r in math_items(split)
    }
    data = []
    while len(data) < WIDTH:
        block = generate(rng)
        queries = {template(split, nums) for nums in block for split in p.TEST}
        if len(queries) != 36 or not queries.isdisjoint(existing):
            continue
        existing.update(queries)
        data.extend(block)
    for i in range(0, len(data), 2):
        a, b = data[i : i + 2]
        col = (0, 1, 3, 2, 2, 2)[index(i)]
        if [j for j in range(4) if a[j] != b[j]] != [col]:
            raise ValueError("Unexpected treatment")
        expected = [{"YES", "NO"}] * 3 + [{"YES"}, {"YES", "NO"}, {"NO"}]
        if {target(a), target(b)} != expected[index(i)]:
            raise ValueError("Invalid matched control")
    return data


def target(nums):
    x, y, u, t = nums
    return q.answer(x + y - u >= t)


def index(i):
    j = i % 18
    return j // 4 if j < 12 else 3 + (j - 12) // 2


@cache
def prompts():
    return [template(s, nums) for s in p.TEST for nums in rows()]


def marker(model, a):
    if model not in n.MODELS or a not in c.ARMS:
        raise ValueError("Invalid test")
    return ROOT / model / (a + ".json")


def config(model, a):
    c.checked(model)
    return {
        "script": checksum(SCRIPT),
        "inputs": digest(prompts()),
        "weights": checksum(c.head(model, a)),
        "body": n.z.export.engine().deployment(model)[1],
        "model": model,
        "condition": a,
        "restore": read(c.study().marker(model, c.RESET))["digest"],
        "native": n.native.built(),
    }


@cache
def checked(model, a, file=None):
    dest = marker(model, a)
    if n.STORE.load(file or dest, config(model, a)) != n.hashes(dest):
        raise ValueError("Changed tile outcomes")
    ids, sec, rss = n.check_rows(dest, n.FLOATS.size, SIZE)
    raw = dest.with_suffix(".bin").read_bytes()[: SIZE * n.FLOATS.size]
    answers = [c.orig.act(s)[0] for s in n.FLOATS.iter_unpack(raw)]
    if (model, a) != (n.MODELS[0], c.DIRECT) and ids != checked(n.MODELS[0], c.DIRECT)[
        1
    ]:
        raise ValueError("Different interventions")
    if a == c.RESET and raw != checked(model, c.DIRECT)[2]:
        raise ValueError("Original model did not restore")
    return answers, ids, raw, sec, rss


def run(model, a):
    dest = marker(model, a)
    if dest.exists():
        return checked(model, a)
    cfg = config(model, a)
    with n.z.export.engine().active(model) as files:
        n.collect(dest, files, prompts(), c.head(model, a))
    n.STORE.save(dest, cfg, n.hashes(dest), lambda f: checked(model, a, f))
    print("Checked arithmetic control", model, a, SIZE, flush=True)


def teacher_score(data, initial, follow):
    if follow or len(initial) != len(data):
        raise ValueError("Expected one turn")
    return [s.strip() if stop else "" for s, _, stop in initial]


@cache
def reference():
    m = isolated(p.ref)
    m.ROOT = ROOT / "reference"
    m.panel = SimpleNamespace(
        SCRIPT=SCRIPT,
        panel=prompts,
        first=lambda v: v,
        advance=lambda v, a: [],
        score=teacher_score,
    )
    return m


def jobs(model):
    starter = n.z.trial.prior.job()
    deps = [c.study().marker(model, c.RESET)]
    if model != n.MODELS[0]:
        deps.append(marker(n.MODELS[0], c.DIRECT))
    for a in c.ARMS:
        dest = marker(model, a)
        yield replace(
            starter,
            key=f"tile-controls-{model}-{a}",
            marker=dest,
            command=(*starter.command[:-2], SCRIPT.name, model, a),
            requires=tuple(deps),
        )
        deps.append(dest)


def teacher_job():
    prev = p.job()
    return replace(
        prev,
        key="tile-controls-teacher",
        marker=reference().marker(p.ref.LONG),
        command=(*prev.command[:-2], SCRIPT.name, "teacher"),
        requires=(prev.marker,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["teacher"]:
            m = reference()
            m.ROOT.mkdir(exist_ok=True, parents=True)
            teacher = m.teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
            for mode in m.MODES:
                m.run(mode, teacher)
        else:
            run(*sys.argv[1:])
