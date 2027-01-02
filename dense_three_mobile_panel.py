"""Measure transfer across word positions, novel combinations and novel roots."""

import sys
from functools import cache
from pathlib import Path

import dense_three_contrast_reason as reasoning
import dense_three_unit_fit as prior
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = prior.ROOT / "mobile"
REF, DEST = ROOT / "direct.json", ROOT / "long.json"
source = prior.panel
teacher = source.reference
STORE = source.STORE
TRAIN = prior.solver.panel.N + source.TRAIN
TEST = 384
PHRASES = (
    ("at least", "less than"),
    ("greater than", "not greater than"),
    ("not below", "below"),
    ("no smaller than", "smaller than"),
)
KINDS = ("plain comparison", "known negation", "recombined", "new root")


def examples(names):
    gen = isolated(source)
    gen.SEED = 904117
    templates = gen.examples(names, True)
    out = []
    for i, group in enumerate(names[24:]):
        name = group[1]
        for word, pair in enumerate(PHRASES):
            for row in templates[i * 16 : i * 16 + 8]:
                unit, side = row["unit"], row["side"]
                amount = ("magnitude " if unit else "") + f"{row['cutoff'] / 10:.1f}"
                if i % 2:
                    question = f"Take the sample month for the {name} exhibit. Was the global peak earthquake magnitude {pair[side]} {amount}?"
                else:
                    question = f"During the month sampled by the {name} exhibit, was the world's largest earthquake {pair[side]} {amount}?"
                rest = row["user"].split("\n", 1)[1]
                out.append(
                    dict(
                        row,
                        user=question + "\n" + rest,
                        word=word,
                        alternative=int(word >= 2),
                    )
                )
    return validate(out)


def validate(qs):
    if len(qs) != TEST or len({q["user"] for q in qs}) != TEST:
        raise ValueError("Nonunique transfer prompts")
    for i, q in enumerate(qs):
        ask, *rest = q["user"].splitlines()
        s = q["side"]
        if (q["subject"], q["word"], q["unit"], s, q["above"]) != (
            i // 32,
            i // 8 % 4,
            i // 4 % 2,
            i // 2 % 2,
            i % 2,
        ):
            raise ValueError("Changed transfer design")
        op = PHRASES[q["word"]][s]
        amount = ("magnitude " if q["unit"] else "") + f"{q['cutoff'] / 10:.1f}?"
        value = round(float(q["gold"].split()[-1]) * 10)
        if (
            not ask.endswith(f" {op} {amount}")
            or q["cutoff"] in (72, value)
            or (value > q["cutoff"]) != q["above"]
            or q["gold"].split()[0] != ("YES" if s != q["above"] else "NO")
            or qs[i ^ 1]["user"].splitlines()[0] != ask
            or qs[i ^ 2]["gold"].split()[1:] != q["gold"].split()[1:]
            or any(qs[i ^ k]["user"].splitlines()[1:] != rest for k in (2, 4, 8, 16))
            or (
                q["unit"]
                and ask.replace("magnitude " + amount.split()[-1], amount.split()[-1])
                != qs[i ^ 4]["user"].splitlines()[0]
            )
        ):
            raise ValueError("Unmatched counterfactual")
    return qs


@cache
def panel():
    rows = examples(source.data.checked()["names"])
    if {q["user"] for q in rows} & {q["user"] for q in source.panel(True)}:
        raise ValueError("Repeated development prompt")
    return rows


def queries(training):
    if training:
        raise ValueError("Evaluation only")
    return panel()


def config(training):
    return {
        "source": checksum(SCRIPT),
        "driver": checksum(teacher.SCRIPT),
        "base": checksum(source.SCRIPT),
        "names": read(source.data.READY)["digest"],
        "batch": teacher.BATCH,
        "engine": teacher.old.data.source.reference.config(),
        "prompts": digest(queries(training)),
    }


direct = isolated(teacher)
direct.REF, direct.config, direct.queries = REF, config, queries
checked = direct.checked


def run_direct():
    if REF.is_file():
        return checked(False)
    ROOT.mkdir(exist_ok=True, parents=True)
    part = REF.with_suffix(".progress")
    items = checked(False, part, True) if part.exists() else []
    qs = panel()
    if len(items) < TEST:
        model = teacher.teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
        if model.thinking:
            raise ValueError("Wrong generation mode")
    for i in range(len(items), TEST, teacher.BATCH):
        prompts = [(q["system"], q["user"]) for q in qs[i : i + teacher.BATCH]]
        answers = model.generate(prompts, 24)
        items.extend(
            [[digest(key), *r] for key, r in zip(prompts, answers, strict=True)]
        )
        STORE.save(part, config(False), items, lambda p: checked(False, p, True))
        print("Verified direct teacher", len(items), flush=True)
    checked(False, part)
    part.replace(REF)


long = isolated(reasoning)
long.direct, long.SCRIPT, long.DEST = direct, SCRIPT, DEST


@cache
def prompts():
    rows = [
        long.Query(i, digest((q["system"], q["user"])), q["system"], q["user"])
        for i, q in enumerate(panel())
    ]
    if (
        len({r.uid for r in rows}) != TEST
        or len({r.system for r in rows}) != 1
        or TEST % long.clock.BATCH
    ):
        raise ValueError("Invalid reasoning panel")
    return rows


def deliberating():
    return long.align(prompts(), long.verified(DEST))


long.prompts, long.checked = prompts, deliberating
long.direct.SCRIPT = SCRIPT
baseline = long.config


@cache
def extended():
    return {**baseline(), "budget_driver": checksum(reasoning.SCRIPT)}


long.config = extended


def jobs():
    from campaign import Work

    for mode, path, deps in (
        ("direct", REF, (source.data.READY, prior.READY)),
        ("long", DEST, (REF,)),
    ):
        yield Work(
            "mobile-teacher-" + mode,
            path,
            ("./vllm-run", "memory_watch.py", SCRIPT.name, mode),
            deps,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"direct": run_direct, "long": long.run}[sys.argv[1]]()
