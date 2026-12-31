"""Freeze interactive lamp-order pairs and measure the local teacher."""

import itertools
import random
import secrets
import string
import sys
from pathlib import Path

import cognition
import dense_joint_memory as m
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f = m.d.f
live = f.live
SCRIPT = Path(__file__)
ROOT = m.ROOT / "opening"
SEAL, INPUTS, TEACHER = (
    ROOT / (name + ".json") for name in ("pairs", "inputs", "teacher")
)
PERMS = tuple("".join(v) for v in itertools.permutations("123"))
ARMS = ("free", "fixed", "modal", "reset")
LIMIT = 10
FRACTION = 0.670


def excluded():
    import fresh_rank
    import rule_budget_panel
    import rule_recover_holdout

    draws = (f, m.d.previous, m.d)
    old = [
        f.h.panel(tuple(read(f.h.SEAL)["registration"]["seeds"])),
        ((), live.layouts()),
        f.h.repeat.panel(),
        fresh_rank.panel(),
        rule_recover_holdout.panel(),
        rule_budget_panel.panel(),
        ((), cognition.games()),
    ]
    keys = {"".join(sorted(g[0])) for _, games in old for g in games}
    keys.update("".join(sorted(k)) for _, labels in f.b.t.f.obs.GAMES for k in labels)
    keys.update(
        "".join(sorted(k)) for z in draws for labels in z.BUTTONS for k in labels
    )
    return keys


def draw(seed, used):
    # Each wiring gets two different targets. Within a label set each target
    # appears once on each side, with a single transposition between sides.
    rng = random.Random(seed)
    available = [
        "".join(t)
        for t in itertools.combinations(string.ascii_uppercase, 3)
        if "".join(t) not in used
    ]
    pairs = []
    for name in rng.sample(available, 4):
        left = list(PERMS)
        rng.shuffle(left)
        right = list(PERMS)
        while True:
            rng.shuffle(right)
            if all(sum(x != y for x, y in zip(a, b)) == 2 for a, b in zip(left, right)):
                break
        pairs.extend(
            ((name, w, a), (name, w, b))
            for w, a, b in zip(PERMS, left, right, strict=True)
        )
    rng.shuffle(pairs)
    return [g for pair in pairs for g in pair]


def config():
    return {
        "script": checksum(SCRIPT),
        "runtime": m.p.runtime(),
        "generator": checksum(Path(cognition.__file__)),
        "tokenizer": checksum(Path(f.h.repeat.__file__)),
        "teacher": live.spec("teacher", "ordinary")["model"],
        "development": read(m.marker(m.WIDE))["digest"],
        "files": {w: m.b.pin(w, m.j.JOINT) for w in m.j.WIDTHS},
        "arms": list(ARMS),
        "common_length": LIMIT,
        "budget": live.BUDGET,
        "fraction": FRACTION,
        "trials": 48,
        "target": "both exact, raw, autonomous",
    }


def panel(file=SEAL):
    row = m.c.load(file, config())
    keys = excluded()
    games = draw(row["seed"], keys)
    if (
        digest((live.GAME, games)) != row["games"]
        or len(set(games)) != 48
        or {g[0] for g in games} & keys
    ):
        raise ValueError("Different interactive games")
    return games


def register():
    ROOT.mkdir(exist_ok=True, parents=True)
    if not SEAL.exists():
        seed = secrets.randbits(63)
        games = draw(seed, excluded())
        m.c.save(
            SEAL, config(), {"seed": seed, "games": digest((live.GAME, games))}, panel
        )
    print("Frozen interactive pairs", len(panel()) // 2, flush=True)


def dataset(file=INPUTS):
    games = panel()
    data = m.c.load(file, {"seal": read(SEAL)["digest"]})
    ps = live.pr.prompts([], games)
    ids = data["ids"]
    if (
        data["digest"] != digest((ps, ids))
        or len(ps) != len(ids)
        or len(set(map(tuple, ids))) != len(ids)
        or any(not t or t[-1] != 34 or len(t) >= 768 for t in ids)
    ):
        raise ValueError("Changed tokenization")
    return [], games, dict(zip(ps, ids, strict=True))


def prepare():
    if not INPUTS.exists():
        data = f.h.repeat.tokenize(([], panel()))
        m.c.save(INPUTS, {"seal": read(SEAL)["digest"]}, data, dataset)
    print("Verified all legal paths", len(dataset()[2]), flush=True)


def plan(inputs):
    cfg = live.spec("teacher", "ordinary")
    cfg.update(
        cases=digest([]),
        layouts=digest((live.GAME, inputs[1])),
        inputs=read(INPUTS)["data"]["digest"],
        registration=read(SEAL)["digest"],
        memory_fraction=FRACTION,
    )
    live.verify_panel_inputs(cfg, inputs)
    return cfg


def validate(games, rows):
    for i, ((k, w, t), r) in enumerate(zip(games, rows, strict=True)):
        played = r["moves"]
        if (
            len(set(played)) != len(played)
            or set(played) - set(k)
            or len(played) > 2
            or r["uid"] != str(i)
            or type(r["done"]) != bool
            or type(r["correct"]) != bool
        ):
            raise ValueError("Invalid test buttons")
        history = "".join(f"Test {a} lit lamp {w[k.index(a)]}.\n" for a in played)
        answer = "".join(k[w.index(lamp)] for lamp in t)
        if (
            r["history"] != history
            or ("final" in r) != (len(played) == 2)
            or (not r["done"] and r.get("final", ""))
            or r["correct"] != (r["done"] and r.get("final", "") == answer)
        ):
            raise ValueError("Invalid game score")


def teacher(file=TEACHER):
    data = read(file)
    inputs = dataset()
    live.check_panel(data, plan(inputs), *inputs[:2])
    validate(inputs[1], data["games"])
    return data


def evaluate():
    if not TEACHER.exists():
        from teach_large import LargeTeacher

        inputs = dataset()
        cfg = plan(inputs)
        tmp = TEACHER.with_suffix(".pending.json")
        print("Testing 120B on 24 interactive pairs at", FRACTION, flush=True)
        model = LargeTeacher(context=1536, memory_fraction=FRACTION)
        live.run_plan(tmp, cfg, panel_inputs=inputs, teacher_engine=model)
        teacher(tmp)
        tmp.replace(TEACHER)
    print("Verified 120B", sum(z["correct"] for z in teacher()["games"]), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "opening-register",
        SEAL,
        (".local/research-tools/bin/python", "-u", SCRIPT.name, "register"),
        (m.marker(m.WIDE), m.j.DONE),
    )
    yield Work(
        "opening-inputs", INPUTS, ("./torch-run", SCRIPT.name, "prepare"), (SEAL,)
    )
    yield Work(
        "opening-teacher",
        TEACHER,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (SEAL, INPUTS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"register": register, "prepare": prepare, "teacher": evaluate}[sys.argv[1]]()
