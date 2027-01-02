"""Change only the order of question and evidence on independent register decisions."""

import random
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_held as h
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
t, q, n, z = h.t, h.q, h.n, h.z
ROOT = h.ROOT / "order"
DONE = ROOT / "keys" / "verified.json"
SEED = 276349
SIZE = 24
TEST = ("list-first", "ask-first", "new-list-first", "new-ask-first")
PAIRS = (TEST[:2], TEST[2:])
STRIDE = h.STRIDE


def old_codes():
    return {int(r.target) for s in q.ALL for r in q.panel(s)}


@cache
def problems():
    rng = random.Random(SEED)
    codes = rng.sample(sorted(set(range(100, 1000)) - old_codes()), SIZE * 2)
    out = []
    for i in range(SIZE):
        a, b = rng.sample(q.t.q.NAMES, 2)
        u, v = map(str, codes[i * 2 : i * 2 + 2])
        for side, name in enumerate(rng.sample([a, b], 2)):
            out.append((i, side, name, a, b, u, v))
    return out


def phrases(record, other):
    _, _, name, a, b, u, v = record
    if other:
        return (
            f"The register for {b} is {v}, and the one for {a} is {u}.",
            f"Give the register number assigned to {name}.",
        )
    return (
        f"{a} uses register {u}. {b} uses register {v}.",
        f"Which register serves {name}?",
    )


@cache
def panel(s):
    j = TEST.index(s)
    rows = []
    for r in problems():
        i, side, name, a, _, u, v = r
        parts = phrases(r, j >= 2)
        text = " ".join(parts[::-1] if j % 2 else parts)
        rows.append(q.Case(q.ROUTE, i, side, (q.DIRECT, text), u if name == a else v))
    return rows


def prompts():
    return [v.prompt for s in TEST for v in panel(s)]


@cache
def validate():
    q.validate()
    unique = {int(x.target) for x in panel(TEST[0])}
    if (
        len(unique) != 2 * SIZE
        or unique & old_codes()
        or len(set(prompts())) != 8 * SIZE
    ):
        raise ValueError("Prompt or code reuse")
    for s in TEST:
        for i, v in enumerate(panel(s)):
            if v._replace(prompt=panel(TEST[0])[i].prompt) != panel(TEST[0])[i]:
                raise ValueError("Order changed ground truth")
            if v.target == panel(s)[i ^ 1].target:
                raise ValueError("Register unchanged")
    return digest([SEED, checksum(SCRIPT), checksum(q.SCRIPT), prompts()])


@cache
def study():
    m = isolated(q)
    m.TEST, m.ROOT, m.SCRIPT, m.validate, m.panel = TEST, ROOT, SCRIPT, validate, panel
    return m


def config():
    return {**h.config(), "driver": checksum(h.SCRIPT), "order": validate()}


@cache
def checked(file=DONE):
    if n.STORE.load(file, config()) != n.hashes(DONE):
        raise ValueError("Corrupt order trace")
    ids = n.check_rows(DONE, STRIDE, len(prompts()))[0]
    if max(map(len, ids)) > h.k.MAXLEN or set(map(tuple, ids)) & set(
        map(tuple, h.checked())
    ):
        raise ValueError("Duplicate or truncated prompt")
    return ids


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    with (
        z.export.engine().active(z.f.MODEL) as files,
        z.opened(files, z.EDGE) as (paths, body),
    ):
        if body != cfg["body"]:
            raise ValueError("Wrong model")
        result = h.runner.execute(DONE, paths, prompts(), "keys")
    n.STORE.save(DONE, cfg, result, checked)
    print("Verified new order activations", len(checked()))


def job():
    prev = list(h.jobs())[-1]
    return replace(
        prev,
        key="receipts-open-order-trace",
        marker=DONE,
        command=(*prev.command[:-1], SCRIPT.name),
        requires=(h.DONE,),
    )


def teacher_job():
    prev = list(t.jobs())[-1]
    return replace(
        prev,
        key="receipts-open-order-teacher",
        marker=study().reference(TEST[-1]).marker(q.p.ref.LONG),
        command=(*prev.command[:-2], SCRIPT.name, "teacher"),
        requires=(DONE, prev.marker),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["teacher"]:
            validate()
            teacher = q.p.ref.teach_large.LargeTeacher(
                context=1024, memory_fraction=0.695
            )
            for mode in q.p.ref.MODES:
                for s in TEST:
                    ref = study().reference(s)
                    ref.ROOT.mkdir(exist_ok=True, parents=True)
                    ref.run(mode, teacher)
        elif not sys.argv[1:]:
            run()
        else:
            raise ValueError("Unknown order operation")
