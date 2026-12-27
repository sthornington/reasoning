"""Fresh off-tool retention test for the report and tool edits at equal answer caps."""

import argparse
import itertools
import random
from functools import lru_cache

from argument_study import ARMS as ARGUMENTS
from argument_study import COMPOSE
from argument_study import model as argument
from cognition import DIRECT, GAME, OUT, game_prompt, play, puzzles
from compact_transfer import DISTILL, PATH_EDITS, RECIPES
from compact_transfer import model as compact
from condition_study import edited, source
from dispatch_study import trained as lookup
from extended_study import BATCH, LIMIT, configure
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from rolling_tasks import KINDS, panel
from route_transfer import load_checked
from skills_probe import LAB, Case, digest
from teacher_report import paired_questions, scores
from width_study import SEEDS, parent, read

ROOT = OUT / "retention"
MODES = {"direct": 24, "deliberating": LIMIT}
# Hash the named text parameters only, in backbone coordinates. The source
# checkpoint also contains a vision model which is never used in this test.
ORIGINALS = {
    "student": (
        3429006336,
        "14244e9c71ba1da3f2ead9ddea5c021e3ce22e95f8a4399895d2184df03cae23",
    ),
    "wide": (
        3429006336,
        "793ed5ed459f1a7ba45240ab6cfbfb300078ec601f919fe49b162e7d7e9cf35d",
    ),
    "core": (
        3221978112,
        "794a71553c965ddb50658f7cd9b63386e9cfd2032528fd3a4ba1e714d9743600",
    ),
}
ANCESTORS = {
    "student": "Unedited Ministral 3B",
    "core": "First 3.22B export",
    "wide": "Matched 3.43B training",
    "from_nemotron": "3.22B answer training",
    "iq_program_1917": "3.22B search training",
    "narrow_1917_5120_conditional": "2.45B before transplant",
}


def original_id(engine, name):
    from core_fit import backbone_of, ntext

    text = backbone_of(engine)
    if engine.model.lm_head.weight is not text.embed_tokens.weight:
        raise ValueError("Expected tied language head")
    observed = ntext(engine), fingerprint(text)
    if observed != ORIGINALS[name]:
        raise ValueError("Changed language backbone")
    return observed[1]


def expected_id(name):
    if name == "teacher":
        return path_for(name).name
    if name in ORIGINALS:
        return ORIGINALS[name][1]
    return read(LAB / name / "export.json")["digest"]


def models(seed):
    from closing_edit import candidates as closing
    from context_fit import candidates as context
    from depth_fit import candidates as steps
    from interchange_fit import candidates as interchanges
    from relay_study import ARMS as RELAYS
    from relay_study import edited as relay
    from route_parent import candidates as fullwidth
    from route_restore import candidates as restored
    from switch_study import ARMS
    from switch_study import edited as buttons

    return {
        parent(seed): "3.22B parent",
        **restored(seed),
        **closing(seed),
        **context(seed),
        **interchanges(seed),
        **fullwidth(seed),
        **{n: "Steps, one pass · " + title for n, title in steps(seed).items()},
        **{relay(seed, k): "Relay · " + title for k, title in RELAYS.items()},
        **{buttons(seed, k): "Switch · " + title for k, title in ARMS.items()},
        **{
            argument(seed, k): ARGUMENTS[k]
            for k in ("stop", "teacher", "constant", "rotated", *COMPOSE)
        },
        lookup(seed, "keys"): "2.45B lookup",
        source(seed): "2.63B reader",
        edited(seed, "gain"): "Mapped gain",
        edited(seed, "small"): "Mapped 5%",
        edited(seed, "graft"): "Lookup transplant",
        compact(seed, "joint"): "2.45B transplant",
        compact(seed, "thin"): "1.96B transplant",
        compact(seed, "protect"): "2.45B mapped blocks",
        compact(seed, "sitecontrol"): "2.45B random blocks",
        compact(seed, "nearzero"): "2.45B weak blocks",
        **{compact(seed, k): RECIPES[k][-1] for k in DISTILL},
        **{compact(seed, k): RECIPES[k][-1] for k in PATH_EDITS},
        edited(seed, "combined"): "Lookup and gain",
        edited(seed, "mentor"): "Deliberating labels",
    }


def layouts():
    rng = random.Random(540132)
    return [
        (keys, "".join(mapping), "".join(rng.sample("123", 3)))
        for keys in ("DEF", "MNO", "STU", "VWX")
        for mapping in itertools.permutations("123")
    ]


def grids(seed=778287):
    # Eight square symmetries. Every demonstration has nine distinct symbols,
    # so that no two symmetries agree on the observed input.
    rng = random.Random(seed)

    def display(s):
        return "/".join(s[i : i + 3] for i in range(0, 9, 3))

    def draw():
        return "".join(rng.sample("012345678", 9))

    rules = (
        "012345678",
        "630741852",
        "876543210",
        "258147036",
        "210543876",
        "678345012",
        "036147258",
        "852741630",
    )
    for i, perm in enumerate(rules * 2):

        def transform(s, perm=perm):
            return "".join(s[int(x)] for x in perm)

        demos = [draw() for _ in range(3)]
        start = draw()
        j = rng.randrange(9)
        changed = start[:j] + "9" + start[j + 1 :]
        stem = "Infer the shared transformation of each 3 by 3 grid. Slashes separate rows. Give only the transformed grid.\n"
        stem += "".join(
            f"{display(x)} becomes {display(transform(x))}\n" for x in demos
        )
        for bit, x in enumerate((start, changed)):
            yield Case(
                f"rule-{i}-{bit}",
                "rule",
                stem + display(x) + " becomes",
                display(transform(x)),
            )


@lru_cache(maxsize=1)
def questions():
    items = panel(316190, "eval", {k: 4 for k in KINDS})
    items.extend(Case(f"{k}-{uid}", k, q, a) for k, uid, q, a in puzzles(935139, 16))
    items.extend(grids())
    if (
        len(items) != 224
        or len({q.prompt for q in items}) != len(items)
        or len({q.uid for q in items}) != len(items)
    ):
        raise ValueError("Duplicate reasoning question")
    return items


def metadata(identity, mode):
    game = layouts()
    templates = [
        game_prompt("DEF", s, "312") for s in ("", "first\n", "first\nsecond\n")
    ]
    return {
        "model": identity,
        "mode": mode,
        "limit": MODES[mode],
        "digest": digest(questions()),
        "game": digest((GAME, game, templates)),
        "system": DIRECT,
    }


def validate(record, identity, mode):
    if any(record[k] != v for k, v in metadata(identity, mode).items()):
        raise ValueError("Changed reasoning guard")
    answers = scores(record, questions())
    if any(not 0 <= r["length"] <= MODES[mode] for r in record["rows"]):
        raise ValueError("Answer over budget")
    pairs, groups = paired_questions(questions(), answers)
    games = record["games"]
    if [g["uid"] for g in games] != [str(i) for i in range(len(layouts()))] or any(
        g["correct"] and (not g["done"] or len(set(g["moves"])) != 2) for g in games
    ):
        raise ValueError("Incomplete play")
    for game, (buttons, mapping, _) in zip(games, layouts(), strict=True):
        moves = game["moves"]
        if (
            len(moves) > 2
            or len(set(moves)) != len(moves)
            or not set(moves) <= set(buttons)
        ):
            raise ValueError("Illegal test sequence")
        expected = "".join(
            f"Test {v} lit lamp {mapping[buttons.index(v)]}.\n" for v in moves
        )
        if game["history"] != expected:
            raise ValueError("Feedback did not match the hidden layout")
    return answers, pairs, groups


class Batched:
    def __init__(self, engine, size):
        self.engine = engine
        self.size = size

    def generate(self, prompts, budget):
        return [
            answer
            for j in range(0, len(prompts), self.size)
            for answer in self.engine.generate(prompts[j : j + self.size], budget)
        ]


def evaluate(engine, name, identity, mode, *, root=None):
    path = (ROOT if root is None else root) / name / f"{mode}.json"
    if path.exists():
        validate(read(path), identity, mode)
        return
    info = metadata(identity, mode)
    limit = info["limit"]
    runner = Batched(engine, 24 if name == "teacher" else BATCH)
    pending = path.with_suffix(".partial")
    state = read(pending) if pending.exists() else {**info, "rows": []}
    qs = questions()
    n = len(state["rows"])
    if any(state[k] != v for k, v in info.items()) or [
        r["uid"] for r in state["rows"]
    ] != [q.uid for q in qs[:n]]:
        raise ValueError("Inconsistent partial guard")
    for j in range(n, len(qs), runner.size):
        batch = qs[j : j + runner.size]
        results = runner.generate([(DIRECT, q.prompt) for q in batch], limit)
        for q, (text, length, done) in zip(batch, results, strict=True):
            pred = text.strip() if done else ""
            state["rows"].append(
                {
                    "uid": q.uid,
                    "domain": q.domain,
                    "done": done,
                    "length": length,
                    "pred": pred,
                    "correct": done and pred.casefold() == q.answer.casefold(),
                }
            )
        write(pending, state)
        print(name, mode, len(state["rows"]), flush=True)
    state["games"] = play(runner, layouts(), budget=limit)
    validate(state, identity, mode)
    write(path, state)


def run(name, engine=None):
    if name == "teacher":
        from teach_large import LargeTeacher

        if engine is None:
            engine = LargeTeacher(context=1536, memory_fraction=0.695)
        identity = path_for(name).name
    else:
        if engine is not None:
            raise ValueError("Only share teacher")
        if name in ORIGINALS:
            from skills_probe import load_engine

            engine = load_engine(name)
            identity = original_id(engine, name)
        else:
            engine, identity = load_checked(name)
        if name in ANCESTORS:
            from portable_reasoning import verified_inputs

            verified_inputs(engine.tok)
    if engine.thinking:
        raise ValueError("Expected direct engine first")
    try:
        evaluate(engine, name, identity, "direct")
        if name == "teacher":
            engine.thinking = True
        else:
            configure(engine)
        evaluate(engine, name, identity, "deliberating")
    finally:
        if name == "teacher":
            engine.thinking = False
    if name in ORIGINALS:
        original_id(engine, name)
    elif name != "teacher" and fingerprint(engine.model) != identity:
        raise RuntimeError("Model changed")
    write(
        ROOT / name / "complete.json", {"model": identity, "guard": digest(questions())}
    )


def job(name):
    from campaign import Work

    leader = name == "teacher"
    deps = (
        () if leader else (LAB / name / "export.json", ROOT / "teacher/complete.json")
    )
    if name in ORIGINALS:
        deps = (ROOT / "teacher/complete.json",)
    if name.startswith("interchange_"):
        from interchange import BASE

        deps += (BASE / name / "complete.json",)
    if name.startswith("buttons_"):
        from switch_study import ROOT as BUTTONS

        deps += (BUTTONS / name / "complete.json",)
    if name.startswith(("relay_", "restore_", "closing_", "fullwidth_")):
        from relay_study import ROOT as RELAY

        deps += (RELAY / name / "complete.json",)
    if name.startswith("stepfit_"):
        from relay_study import ROOT as RELAY

        deps += (RELAY / name / "depth-fit-check.json",)
    driver = ("./vllm-run", "memory_watch.py") if leader else ("./torch-run",)
    return Work(
        "reasoning-guard-" + name,
        ROOT / name / "complete.json",
        (*driver, "reasoning_guard.py", name),
        deps,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "name",
        choices=[
            "teacher",
            *ANCESTORS,
            *(name for seed in SEEDS for name in models(seed)),
        ],
    )
    run(p.parse_args().name)
