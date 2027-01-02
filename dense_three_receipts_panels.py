"""Disjoint calibration and transfer episodes for separating order from evidence."""

import random
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_order as p
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
q, n, t = p.q, p.n, p.t
ROOT = p.ROOT / "balance"
TRAIN, TEST = SPLITS = ("calibrate", "replicate")
SIZES = {TRAIN: 16, TEST: 24}
SEED = 297551
NEW = ("parallel-list", "parallel-ask", "number-list", "number-ask")


@cache
def source(split):
    if split not in SPLITS:
        raise ValueError("Unexpected split")
    m = isolated(p)
    m.ROOT = ROOT / split
    m.DONE = m.ROOT / "trace" / "verified.json"
    # The template's default argument captured its original path at import.
    verify = m.checked
    m.checked = lambda file=None: verify(m.DONE if file is None else file)
    m.SCRIPT = SCRIPT
    m.SIZE = SIZES[split]
    m.SEED = SEED
    m.TEST = p.TEST + (NEW if split == TEST else ())
    m.PAIRS = tuple(zip(m.TEST[::2], m.TEST[1::2], strict=True))
    rng = random.Random(SEED)
    prior = p.old_codes() | {int(v.target) for v in p.panel(p.TEST[0])}
    codes = rng.sample(sorted(set(range(100, 1000)) - prior), 2 * sum(SIZES.values()))
    names = rng.sample(list(q.t.q.NAMES), 24)
    if split == TRAIN:
        names = names[:12]
    else:
        names = names[12:]
        codes = codes[2 * SIZES[TRAIN] :]
        rng = random.Random(SEED + 1)
    cases = []
    for i in range(m.SIZE):
        a, b = rng.sample(names, 2)
        u, v = map(str, codes[2 * i : 2 * i + 2])
        for side, name in enumerate(rng.sample((a, b), 2)):
            cases.append((i, side, name, a, b, u, v))
    m.problems = lambda: cases

    @cache
    def panel(form):
        j = m.TEST.index(form)
        rows = []
        for record in cases:
            i, side, name, a, b, u, v = record
            if j < 4:
                parts = p.phrases(record, j >= 2)
            else:
                listing = (
                    f"The register at {a} is {u}. The register at {b} is {v}."
                    if j < 6
                    else f"Register {u} belongs to {a}. Register {v} belongs to {b}."
                )
                parts = listing, f"Which register belongs to {name}?"
            text = " ".join(parts[::-1] if j % 2 else parts)
            rows.append(
                q.Case(q.ROUTE, i, side, (q.DIRECT, text), u if name == a else v)
            )
        return rows

    @cache
    def validate():
        p.validate()
        unique = {int(x.target) for x in panel(m.TEST[0])}
        if (
            len(unique) != 2 * m.SIZE
            or unique & prior
            or len(set(m.prompts())) != len(m.TEST) * 2 * m.SIZE
        ):
            raise ValueError("Reused episode or code")
        for form in m.TEST:
            for i, v in enumerate(panel(form)):
                if (
                    v._replace(prompt=panel(m.TEST[0])[i].prompt) != panel(m.TEST[0])[i]
                    or v.target == panel(form)[i ^ 1].target
                ):
                    raise ValueError("Unmatched choices")
        if split == TEST:
            base = source(TRAIN)
            if unique & {int(v.target) for v in base.panel(base.TEST[0])} or set(
                names
            ) & {v[2] for v in base.problems()}:
                raise ValueError("Calibration overlap")
        return digest([split, SEED, checksum(p.SCRIPT), checksum(SCRIPT), m.prompts()])

    m.panel, m.validate = panel, validate
    return m


def jobs():
    prev = p.job()
    for split in SPLITS:
        m = source(split)
        yield replace(
            prev,
            key="receipts-open-balance-trace-" + split,
            marker=m.DONE,
            command=(*prev.command[:-1], SCRIPT.name, split),
            requires=(p.DONE,),
        )


def teacher_job():
    prev = p.teacher_job()
    m = source(TEST)
    return replace(
        prev,
        key="receipts-open-balance-teacher",
        marker=m.study().reference(m.TEST[-1]).marker(q.p.ref.LONG),
        command=(*prev.command[:-2], SCRIPT.name, "teacher"),
        requires=(m.DONE, prev.marker),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["teacher"]:
            m = source(TEST)
            m.validate()
            teacher = q.p.ref.teach_large.LargeTeacher(
                context=1024, memory_fraction=0.695
            )
            for mode in q.p.ref.MODES:
                for form in m.TEST:
                    ref = m.study().reference(form)
                    ref.ROOT.mkdir(exist_ok=True, parents=True)
                    ref.run(mode, teacher)
        else:
            source(*sys.argv[1:]).run()
