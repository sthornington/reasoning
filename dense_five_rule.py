"""Freeze new five-clue decisions before the first inference on them."""

import itertools
import random
import re
import secrets
import subprocess
import sys
from collections import Counter
from functools import cache, lru_cache
from pathlib import Path
from time import monotonic

import dense_rule_deadline as clock
import dense_start_trial as trial
import dense_turn as m
from binding_portable import checksum
from skills_probe import digest
from width_study import read

g, ref, z, p = trial.g, trial.ref, trial.z, trial.p
live, logic = g.live, g.g
ROOT = m.ROOT / "five"
LOCK, INPUTS, TEACHER = (ROOT / x for x in ("seal.json", "inputs.json", "teacher.json"))
FORCED = m.w.m.OTHER
ARMS = (z.SELF, z.START, m.NEW, m.OLD, m.DROP, FORCED, ref.LOCAL)
COUNTS = (1, 4)
BODY = re.compile(r" The holder is (not )?one of \[([^\]]+)\]\.")


@cache
def structures():
    candidates = [s for n in (1, 2, 3) for s in itertools.combinations(range(4), n)]
    pools = {k: set() for k in g.CLASSES}
    for sets in itertools.combinations(candidates, 5):
        for flags in itertools.product((False, True), repeat=5):
            sides = tuple(zip(sets, flags, strict=True))
            values = logic.counts(sides)
            if any(values.count(n) != 1 for n in COUNTS):
                continue
            if len(set(values)) == 3 and set(values) <= set(range(1, 5)):
                pools[g.TIED].add(g.identity(sides))
            elif len(set(values)) == 4 and set(values) & {0, 5}:
                pools[g.FOUR].add(g.identity(sides))
    if [len(x) for x in pools.values()] != [110, 28]:
        raise ValueError("Changed five-clue space")
    return {k: tuple(sorted(v)) for k, v in pools.items()}


def render(names, clauses, n):
    term = {1: "one", 4: "four"}[n]
    return (
        f"One of {', '.join(names)} holds a key. Exactly {term} of these five statements must be true."
        + "".join(
            f" The holder is {'not ' if negative else ''}one of [{', '.join(names[j] for j in side)}]."
            for side, negative in clauses
        )
    )


def check_text(q):
    header, body = q.prompt.split(" must be true.", 1)
    term = {1: "one", 4: "four"}[q.required]
    if (
        header
        != "One of "
        + ", ".join(q.names)
        + " holds a key. Exactly "
        + term
        + " of these five statements"
    ):
        raise ValueError("Incorrect target")
    clauses = list(BODY.finditer(body))
    if len(clauses) != 5 or "".join(v[0] for v in clauses) != body:
        raise ValueError("Missing statement")
    options = set(q.names)
    totals = Counter()
    distinct = set()
    for match in clauses:
        group = set(match[2].split(", "))
        if not group < options or not group or match[2] in distinct:
            raise ValueError("Invalid candidates")
        distinct.add(match[2])
        totals.update(options - group if match[1] else group)
    if tuple(totals[x] for x in q.names) != q.scores or [
        x for x in q.names if totals[x] == q.required
    ] != [q.answer]:
        raise ValueError("Question disagrees with reference")


def validate(qs):
    if len(qs) != 224 or any(
        len({getattr(q, k) for q in qs}) != 224 for k in ("uid", "prompt")
    ):
        raise ValueError("Duplicate or incomplete")
    counts = Counter()
    for i in range(0, len(qs), 4):
        a, b, c, d = qs[i : i + 4]
        if (
            (a.answer, b.answer) != (d.answer, c.answer)
            or a.answer == b.answer
            or a.scores != b.scores
            or c.scores != d.scores
            or c.scores != tuple(5 - u for u in a.scores)
            or tuple(v.required for v in qs[i : i + 4]) != COUNTS * 2
            or any(q.names != a.names or q.domain != a.domain for q in qs[i : i + 4])
            or len(set(a.names)) != 4
        ):
            raise ValueError("Group mismatch")
        for left, right in ((a, b), (c, d)):
            if left.prompt.replace("Exactly one", "Exactly four") != right.prompt:
                raise ValueError("Changed more than the request")
        for q in qs[i : i + 4]:
            check_text(q)
        for q in (a, b):
            counts[(q.domain, q.required, q.names.index(q.answer))] += 1
    if len(counts) != 16 or set(counts.values()) != {7}:
        raise ValueError("Position imbalance")


@lru_cache(maxsize=4)
def generate(seed):
    rng = random.Random(seed)
    out = []
    seen = set()
    for label, items in structures().items():
        order = list(itertools.permutations(range(4), 2)) * 2
        shift = rng.randrange(1, 4)
        order.extend((i, (i + shift) % 4) for i in range(4))
        rng.shuffle(order)
        for sides, (i, j) in zip(rng.sample(items, 28), order, strict=True):
            if rng.randrange(2):
                sides = g.negate(sides)
            counts = logic.counts(sides)
            perm = rng.choice(
                [
                    p
                    for p in logic.ORDERS
                    if p[counts.index(1)] == i and p[counts.index(4)] == j
                ]
            )
            clauses = list(logic.rename(sides, perm))
            rng.shuffle(clauses)
            seen.add(g.identity(clauses))
            names = tuple(rng.sample(g.t.gen.NAMES, 4))
            for flip, wording in enumerate((clauses, g.negate(clauses))):
                values = logic.counts(wording)
                for n in COUNTS:
                    out.append(
                        g.Question(
                            f"h{len(out) // 4:02d}-{flip}-{n}",
                            label,
                            render(names, wording, n),
                            names[values.index(n)],
                            names,
                            values,
                            n,
                        )
                    )
    if len(seen) != 56:
        raise ValueError("Repeated structure")
    validate(out)
    return out


def files(arm):
    if arm not in ARMS:
        raise ValueError("Unknown student")
    if arm in (z.START, ref.LOCAL):
        return trial.s.files(ref.LOCAL if arm == ref.LOCAL else trial.s.WIDE)
    paths, spec = trial.s.files(trial.s.WIDE)
    if arm in (z.SELF, FORCED):
        target = z.adapter(z.SELF)
        expected = read(z.READY)["data"]["files"][z.SELF]["adapter"]
    else:
        target = m.path(arm)
        expected = read(m.PLAN)["data"]["files"][arm]["adapter"]
    return (paths[0], target), {**spec, "adapter": expected}


def registration(seed):
    qs = generate(seed)
    prior = {q.prompt for q in (*g.study()[0], *g.t.study()[0])}
    if prior & {q.prompt for q in qs}:
        raise ValueError("Previously tested prompt")
    if (clock.CAP, clock.LIMIT, clock.TOTAL) != (
        live.reserve.CAP,
        live.reserve.LIMIT,
        live.BUDGET,
    ):
        raise ValueError("Unmatched timing")
    return {
        "seed": seed,
        "cases": digest(qs),
        "driver": checksum(Path(__file__)),
        "source": [
            checksum(Path(k.__file__))
            for k in (
                clock,
                clock.infer,
                clock.teach_large,
                logic,
                g,
                trial,
                ref,
                trial.n.shared,
            )
        ],
        "adapters": read(m.DONE)["digest"],
        "models": {arm: files(arm)[1] for arm in ARMS},
        "teacher": live.spec("teacher", "ordinary")["model"],
        "primary": "count",
        "targets": list(COUNTS),
        "budget": live.BUDGET,
        "batch": live.BATCH,
        "native": p.built(),
        "override": trial.n.built(),
        "opening": trial.n.choice(FORCED),
    }


def lock(path=LOCK):
    doc = read(path)
    if doc["digest"] != digest(doc["data"]) or doc["data"] != registration(
        doc["data"]["seed"]
    ):
        raise ValueError("Changed holdout")
    return doc


def study(path=INPUTS):
    spec = lock()
    qs = generate(spec["data"]["seed"])
    ids = g.c.load(path, {"registration": spec["digest"]})
    if (
        len(ids) != 224
        or len(set(map(tuple, ids))) != 224
        or any(not x or x[-1] != 34 or len(x) > 768 for x in ids)
    ):
        raise ValueError("Wrong token panel")
    if any(
        len(x) != len(y) or sum(a != b for a, b in zip(x, y, strict=True)) != 1
        for x, y in zip(ids[::2], ids[1::2], strict=True)
    ):
        raise ValueError("Expected one changed token")
    return qs, ids, spec


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    if not LOCK.exists():
        trial.first_checked(study=m)
        plan = registration(secrets.randbits(48))
        for arm, expected in plan["models"].items():
            actual = files(arm)[0]
            if [checksum(p) for p in actual] != [
                expected["model"],
                expected["adapter"],
            ]:
                raise ValueError("Unverified selection")
        tmp = LOCK.with_suffix(".pending")
        g.t.f.write(tmp, {"data": plan, "digest": digest(plan)})
        lock(tmp)
        tmp.replace(LOCK)
    if INPUTS.exists():
        return study()
    spec = lock()
    questions = generate(spec["data"]["seed"])
    inputs = live.pr.prompts(questions, [])
    encoded = g.t.f.h.repeat.tokenize((questions, []))
    if encoded["digest"] != digest((inputs, encoded["ids"])):
        raise ValueError("Changed tokenizer")
    lookup = dict(zip(inputs, encoded["ids"], strict=True))
    ids = [lookup[live.DIRECT, q.prompt] for q in questions]
    g.c.save(INPUTS, {"registration": spec["digest"]}, ids, study)
    print(
        "Sealed",
        len(questions),
        "questions in",
        len(questions) // 4,
        "groups",
        flush=True,
    )


def teacher_plan(panel):
    return {
        "holdout": panel[2]["digest"],
        "inputs": read(INPUTS)["digest"],
        "batch": clock.BATCH,
        "boundary": clock.END,
        "eos": list(clock.EOS),
        "context": 1536,
    }


def teacher(panel, path=TEACHER):
    doc = g.c.load(path, teacher_plan(panel))
    answers = clock.validate(panel[0], doc)
    if len(answers) != 224:
        raise ValueError("Incomplete teacher")
    return answers, doc


def evaluate():
    panel = study()
    if TEACHER.exists():
        return teacher(panel)
    cfg = teacher_plan(panel)
    tmp = TEACHER.with_suffix(".progress")
    data = g.c.load(tmp, cfg) if tmp.exists() else {"rows": [], "seconds": []}
    qs = panel[0]
    n = len(clock.validate(qs, data))
    if n < len(qs):
        engine = clock.teach_large.LargeTeacher(context=1536, memory_fraction=0.695)
        engine.thinking = True
        for offset in range(n, 224, clock.BATCH):
            start = monotonic()
            batch = clock.generate(engine, qs[offset : offset + clock.BATCH])
            data["seconds"].append(monotonic() - start)
            data["rows"].extend(batch)
            g.c.save(
                tmp, cfg, data, lambda file: clock.validate(qs, g.c.load(file, cfg))
            )
            print("Verified five-clue responses", len(data["rows"]), flush=True)
    teacher(study(), tmp)
    tmp.replace(TEACHER)


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Invalid condition")
    return ROOT / (arm + ".json")


def layout(arm, panel):
    _, _, doc = panel
    paths, spec = files(arm)
    if spec != doc["data"]["models"][arm]:
        raise ValueError("Deployment drift")
    views, encoded, mapping, token_digest = ref.orders(panel)
    override = arm == FORCED
    binary = trial.n.built() if override else p.built()
    launch = [str(trial.n.EXE if override else p.EXE), *map(str, paths)]
    if override:
        launch.append(str(doc["data"]["opening"]))
    cfg = {
        **spec,
        "registration": doc["digest"],
        "teacher": read(TEACHER)["digest"],
        "inputs": read(INPUTS)["digest"],
        "binary": binary,
        "arm": arm,
        "bytes": sum(v.stat().st_size for v in paths),
    }
    batches = {}
    for mode, questions in views.items():
        data = questions, [], encoded
        plan = {
            **spec,
            "role": f"five-{arm}-{mode}",
            "mode": "reserve",
            "budget": live.BUDGET,
            "batch": live.BATCH,
            "controller": [live.reserve.CAP, live.reserve.END, live.reserve.LIMIT],
            "cases": digest(questions),
            "layouts": digest((live.GAME, [])),
            "inputs": token_digest,
            "binary": binary,
            "forced": doc["data"]["opening"] if override else None,
        }
        live.verify_panel_inputs(plan, data)
        batches[mode] = plan, data
    cfg["views"] = {k: v[0] for k, v in batches.items()}
    return cfg, batches, mapping, paths, launch


def verify(setup):
    cfg, _, _, paths, _ = setup
    if [checksum(v) for v in paths] != [cfg["model"], cfg["adapter"]] or cfg[
        "binary"
    ] != (trial.n.built() if cfg["arm"] == FORCED else p.built()):
        raise ValueError("Frozen condition changed")


def checked(arm, panel):
    setup = layout(arm, panel)
    verify(setup)
    cfg, views, *_ = setup
    records = g.c.load(marker(arm), cfg)
    return cfg, ref.compare(records, views), records


def run(arm):
    panel = study()
    teacher(panel)
    dest = marker(arm)
    if dest.exists():
        return checked(arm, panel)
    setup = layout(arm, panel)
    verify(setup)
    cfg, views, ids, _, launch = setup
    log = dest.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            launch,
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            records = trial.n.shared.play(proc, views, ids)
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Unexpected device")
    for record in records.values():
        record["buffers"] = p.budgets(text, arm, adapter=True)
        record["checksum"] = digest(record)
    verify(setup)
    g.c.save(dest, cfg, records, lambda file: ref.compare(g.c.load(file, cfg), views))
    print(
        "Verified independent file",
        arm,
        "changed paths",
        sum(map(bool, records[ref.b.CHANGED]["divergence"])),
        flush=True,
    )


def jobs():
    from campaign import Work

    program = "dense_five_rule.py"
    yield Work(
        "five-seal",
        INPUTS,
        ("./torch-run", program, "prepare"),
        (trial.first_file(m), m.DONE, trial.n.READY),
    )
    yield Work(
        "five-teacher",
        TEACHER,
        ("./vllm-run", "memory_watch.py", program, "teacher"),
        (INPUTS, clock.DONE),
    )
    cmd = (*g.c.d.job().command[:-2], program)
    for arm in ARMS:
        yield Work("five-" + arm, marker(arm), (*cmd, arm), (INPUTS, TEACHER, p.READY))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        cmd = sys.argv[1]
        if cmd == "prepare":
            prepare()
        elif cmd == "teacher":
            evaluate()
        else:
            run(cmd)
