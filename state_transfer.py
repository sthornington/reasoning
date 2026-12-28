"""Fresh matched tasks crossing a relevant change with a comparable irrelevant change."""

import argparse
import random
from itertools import product

import layer_reserve as z
from inquiry import write
from skills_probe import Case, digest
from width_study import read

live, fit = z.live, z.state
ROOT = fit.ROOT / "transfer"
INPUTS = ROOT / "inputs.json"
SEED = 921946
KINDS = ("inventory", "arrival", "vector", "revision")
FILES = ("state-steps", "state-answers", z.t.BASE, z.t.INTACT, "teacher")
WORK = (z.order.PRIMARY[0], "delta-intact-full", "return-mapped", *z.order.ORIENT)
ALL = (
    *FILES,
    *z.mix.FILES,
    *z.sites.FILES,
    *z.protect.FILES,
    *z.native.FILES,
    *z.route.FILES,
    *z.lift.FILES,
    *WORK,
)
PINNED = "7b7bf0268594610b4483592ff4da1717a6ff25f3ca6d976d53f552eef887cb98"
SIZE = 8


def group(kind, i, rng):
    # Each question asks about exactly one of the two independently edited values.
    if kind == "inventory":
        crates, per = rng.randrange(9, 24), rng.randrange(6, 15)
        removed = rng.randrange(12, 40)
        extras = rng.sample(range(5, 20), 2)

        def question(a, b):
            returns = extras[0] + a
            rejects = extras[1] + b
            q = f"A store has {crates} full cases of {per} mugs. It ships {removed} mugs and receives {returns} good mugs back. A separate depot scraps {rejects} mugs from its own stock. How many mugs are in the store now? Give the integer only."
            return q, str(crates * per - removed + returns)
    elif kind == "arrival":
        labels = rng.sample("ABCDEFGHJKLMNPQRSTUVW", 6)
        slots = [j for j in range(5) if j % 2 == 0]
        j, k = rng.sample(slots, 2)
        order = rng.sample(range(5), 5)
        rank = j + 1 + i % 2

        def question(a, b):
            names = labels.copy()
            for swap, index in ((a, j), (b, k)):
                if swap:
                    names[index], names[index + 1] = names[index + 1], names[index]
            clues = " ".join(
                f"{names[p]} arrived before {names[p + 1]}."
                if p % 2
                else f"{names[p + 1]} arrived after {names[p]}."
                for p in order
            )
            return (
                f"{clues} Count from the earliest arrival. Who was number {rank}? Give one letter.",
                names[rank - 1],
            )
    elif kind == "vector":
        east, north = rng.sample(range(26, 92), 2)
        dx, dy = rng.sample(range(3, 12), 2)
        xmove, ymove = rng.sample(range(12, 21), 2)

        def question(a, b):
            west = xmove + (a if i % 2 else b)
            south = ymove + (b if i % 2 else a)
            axis = "east" if i % 2 else "north"
            q = f"A ship is {east} km east and {north} km north of a dock. It sails {west} km west, {dy} km north, {south} km south and {dx} km east. How many km {axis} of the dock is it now? Give the integer only."
            return q, str(east - west + dx if i % 2 else north + dy - south)
    elif kind == "revision":
        x, y = rng.sample(range(27, 83), 2)
        margin = rng.randrange(1, 7)

        def question(a, b):
            v = x + margin * (2 * a - 1)
            w = y + margin * (2 * b - 1)
            target = f"Lane red. P scored {x}. Q's initial score of {x + 2} is replaced by {v}."
            other = f"Lane blue. P scored {y}. Q's initial score of {y - 2} is replaced by {w}."
            lines = " ".join([target, other] if i % 4 < 2 else [other, target])
            op = "smaller" if i % 2 else "larger"
            return (
                f"{lines} On lane red, who has the {op} final score? Answer P or Q.",
                ("P" if (x < v) == bool(i % 2) else "Q"),
            )
    else:
        raise ValueError("Unknown transfer domain")
    return [
        Case(f"{kind}-{i}-{a}-{b}", kind, *question(a, b))
        for a, b in product(range(2), repeat=2)
    ]


def panel():
    rng = random.Random(SEED)
    qs = []
    for k in KINDS:
        for i in range(SIZE):
            four = group(k, i, rng)
            a, b, c, d = (q.answer for q in four)
            if a != b or c != d or a == c:
                raise ValueError("Broken factorial group")
            qs.extend(four)
    rng.shuffle(qs)
    if len({q.prompt for q in qs}) != len(qs) or {q.prompt for q in qs} & {
        q.prompt for q in live.fresh()
    }:
        raise ValueError("Repeated question")
    return qs


def inputs():
    from transformers import AutoTokenizer

    from infer import path_for

    tok = AutoTokenizer.from_pretrained(
        path_for("student"), fix_mistral_regex=True, local_files_only=True
    )
    live.pr.verified_inputs(tok)
    ids = live.pr.tokenize(tok, requests())["deliberating"]
    data = {"inputs": ids, "digest": digest((requests(), ids))}
    if data["digest"] != PINNED:
        raise ValueError("Tokenization changed")
    write(INPUTS, data)
    print(len(ids), data["digest"], flush=True)


def requests():
    return [(live.DIRECT, q.prompt) for q in panel()]


def cache():
    rec = read(INPUTS)
    if rec["digest"] != PINNED or rec["digest"] != digest((requests(), rec["inputs"])):
        raise ValueError("Changed input cache")
    return rec["digest"], dict(zip(requests(), rec["inputs"], strict=True))


def marker(k):
    if k not in ALL:
        raise ValueError("Unknown transfer subject")
    return ROOT / (k + ".json")


def spec(k):
    marker(k)
    return {
        **z.spec(k),
        "inputs": cache()[0],
        "cases": digest(panel()),
        "layouts": None,
        "transfer": 1,
    }


def score(rows):
    correct = set()
    groups = {}
    for q, r in zip(panel(), rows, strict=True):
        if (
            r["uid"] != q.uid
            or not 0 < r["n"] <= live.BUDGET
            or type(r["done"]) is not bool
            or (not r["done"] and r["pred"])
        ):
            raise ValueError("Changed reply order or length")
        key, a, b = q.uid.rsplit("-", 2)
        success = r["done"] and r["pred"].strip().casefold() == q.answer.casefold()
        groups.setdefault(key, {})[a + b] = success
        if success:
            correct.add(q.uid)
    return {
        "hits": correct,
        "flip": {
            (k, b) for k, g in groups.items() for b in "01" if g["0" + b] and g["1" + b]
        },
        "stable": {
            (k, a) for k, g in groups.items() for a in "01" if g[a + "0"] and g[a + "1"]
        },
        "all": {k for k, g in groups.items() if all(g.values())},
    }


def checked(k):
    doc = read(marker(k))
    data = doc["data"]
    if doc["spec"] != spec(k) or doc["digest"] != digest(data):
        raise ValueError("Changed transfer job")
    resources(k, data)
    return score(data["rows"]), data


def resources(k, data):
    if (
        not 0 < data["seconds"] < 1e5
        or set(data["buffers"])
        != (
            set()
            if k == "teacher"
            else {"model", "KV", "compute"} | ({"adapter"} if k in z.EDITS else set())
        )
        or any(not 0 < x < 1e5 for x in data["buffers"].values())
    ):
        raise ValueError("Unverified runtime")


def collect(k, cfg, qs, prompts, log):
    import time

    from compact_lora_trial import budgets

    settings = {}
    if k != "teacher":
        settings = {"run_log": log, "prompt_ids": prompts}
        if k in z.EDITS:
            settings.update(model_path=z.adapter_base(k), adapter=z.adapter_info(k)[0])
            if z.route.executable(k):
                settings["executable"] = z.route.executable(k)
    rows = []
    seconds = 0
    with live.runner(cfg, **settings) as generate:
        for j in range(0, len(qs), cfg["batch"]):
            current = qs[j : j + cfg["batch"]]
            start = time.monotonic()
            answers = generate([(live.DIRECT, q.prompt) for q in current])
            seconds += time.monotonic() - start
            rows.extend(
                {
                    "uid": q.uid,
                    "done": a.done,
                    "pred": a.text.strip() if a.done else "",
                    "n": a.tokens,
                }
                for q, a in zip(current, answers, strict=True)
            )
            print(k, len(rows), flush=True)
    memory = (
        {}
        if k == "teacher"
        else budgets(log.read_text(errors="replace"), k, adapter=k in z.EDITS)
    )
    return {"rows": rows, "seconds": seconds, "buffers": memory}


def run(k):
    cfg = spec(k)
    data = collect(k, cfg, panel(), cache()[1], marker(k).with_suffix(".log"))
    stats = score(data["rows"])
    write(marker(k), {"spec": cfg, "data": data, "digest": digest(data)})
    if checked(k)[0] != stats:
        raise ValueError("Different replay")
    print(k, {s: len(v) for s, v in stats.items()}, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "state-transfer-inputs",
        INPUTS,
        ("./torch-run", "state_transfer.py", "inputs"),
        (live.INPUTS,),
    )
    yield from trials(FILES)


def trials(arms):
    from campaign import Work

    for k in arms:
        needs = [INPUTS, z.marker(k)]
        cmd = (
            ("./vllm-run", "memory_watch.py")
            if k == "teacher"
            else ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
        )
        yield Work(
            "state-transfer-" + k,
            marker(k),
            (*cmd, "state_transfer.py", k),
            tuple(needs),
        )


def retention(teacher, student):
    def by_kind(k):
        a = {q for q in teacher["all"] if q.startswith(k + "-")}
        b = {q for q in student["all"] if q.startswith(k + "-")}
        return f"{len(a & b)} / {len(a)}"

    return [
        len(teacher["hits"] - student["hits"]),
        len(student["hits"] - teacher["hits"]),
        len(teacher["all"] - student["all"]),
        len(student["all"] - teacher["all"]),
        *(by_kind(k) for k in KINDS),
    ]


def report():
    from followups import row

    stats = {k: checked(k) for k in ALL if marker(k).exists()}
    if not stats:
        return []
    lines = [
        "## Do the repairs handle new tasks and ignore distractions?",
        "",
        "A [fresh test](ACTIVATIONS.md#does-the-calculation-change-transfer-to-new-wording) crosses a relevant change with a second change that should leave the answer alone. Flip and Stable count pairs with both answers right. Complete requires all four answers. Lost counts complete teacher groups missed. Each domain has eight groups. The teacher and students get up to 768 tokens. Each question is independent and presented without solutions or tools. Tokens total the generated lengths reported by each runtime across all 128 questions. Seconds include the batched model calls.",
        "",
        "| File | Right /128 | Flip /64 | Stable /64 | Complete /32 | Teacher lost | Stock /8 | Arrival /8 | Vector /8 | Revision /8 | Tokens | GPU MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order = (
        "teacher",
        z.t.INTACT,
        z.t.BASE,
        "state-steps",
        "state-answers",
        *z.mix.FILES,
        *z.sites.FILES,
        *z.protect.FILES,
        *z.native.FILES,
        *z.route.FILES,
        *z.lift.FILES,
        *WORK,
    )
    for k in order:
        if k not in stats:
            continue
        out, data = stats[k]
        lost = (
            len(stats["teacher"][0]["all"] - out["all"]) if "teacher" in stats else "–"
        )
        lines.append(
            row(
                z.FILES[k],
                *(len(out[s]) for s in ("hits", "flip", "stable", "all")),
                lost,
                *(sum(g.startswith(kind + "-") for g in out["all"]) for kind in KINDS),
                f"{sum(r['n'] for r in data['rows']):,}",
                f"{sum(data['buffers'].values()):,.2f}" if data["buffers"] else "–",
                f"{data['seconds']:.1f}",
            )
        )
    if "teacher" in stats:
        lines += [
            "",
            "### Which teacher successes survived the distraction test?",
            "",
            "Compare the same questions and four-question groups. Lost counts successes unique to the teacher. Added counts successes unique to the student. Each operation shows complete groups kept out of the groups the teacher solved. A gain on one group does not recover a loss on another.",
            "",
            "| File | Replies lost | Replies added | Groups lost | Groups added | Stock | Arrival | Vector | Revision |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k in order:
            if k != "teacher" and k in stats:
                lines.append(
                    row(z.FILES[k], *retention(stats["teacher"][0], stats[k][0]))
                )
    return [*lines, ""]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=(*ALL, "inputs"))
    key = parser.parse_args().key
    if key == "inputs":
        inputs()
    else:
        run(key)
