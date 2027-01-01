"""Hold a factual change fixed and vary which of two independent questions it answers."""

import random
import sys
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_gap_fresh as previous
import dense_three_modes as fit
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "crossed"
READY, DEST, LONG = (
    ROOT / "inputs.json",
    ROOT / "teacher.json",
    ROOT / "ridge19.lora.gguf",
)
PANEL = "crossed"
SEED = 37821671
panel, s, cut = previous.panel, previous.s, previous.cut
N = 1536


def scenario(kind, names, values, states, order, query, direction):
    a, b = names[0], names[3]
    name = names[3 * query]
    cutoff, taken, low, high = values
    op = "at least" if direction else "less than"
    if kind in ("parcel", "inventory"):
        amount = [(low, high)[side][j] for j, side in enumerate(states)]
        if kind == "parcel":
            facts = (
                f"Parcel {a} weighs {amount[0]} kg. Parcel {b} weighs {amount[1]} kg."
            )
            ask = f"Does parcel {name} weigh {op} {cutoff} kg?"
            actual = amount[query] >= cutoff
        else:
            initial = [x + taken for x in amount]
            facts = (
                f"Shelf {a} held {initial[0]} parts. Shelf {b} held {initial[1]} parts. "
                f"A worker removed {taken} parts from each shelf."
            )
            ask = f"Are there {op} {cutoff} parts left on shelf {name}?"
            actual = initial[query] - taken >= cutoff
    elif kind in ("order", "route"):
        edges = []
        for j, state in enumerate(states):
            x, y, z = names[3 * j : 3 * j + 3]
            if kind == "route":
                edges.extend([(x, y), (y, z) if state else (z, y)])
            else:
                edges.extend([(x, y), (y, z)] if state else [(z, y), (y, x)])
        edges = [edges[i] for i in order]
        end = names[3 * query + 2]
        actual = panel.t.reach(edges, name, end)
        if kind == "order":
            if actual == panel.t.reach(edges, end, name):
                raise ValueError("Ambiguous ordering")
            op = "earlier" if direction else "later"
            facts = "There were no ties. " + " ".join(
                f"{x} arrived earlier than {y}." for x, y in edges
            )
            ask = f"Did {name} arrive {op} than {end}?"
        else:
            op = "possible" if direction else "impossible"
            facts = (
                "These are the only one-way flights: "
                + ", ".join(f"{x} to {y}" for x, y in edges)
                + "."
            )
            ask = f"Is it {op} to travel from {name} to {end} using these flights, allowing connections?"
    else:
        raise ValueError("Wrong reasoning task")
    if actual != bool(states[query]):
        raise ValueError("Independent solution disagrees")
    return facts, ask, actual == bool(direction)


@cache
def questions():
    rng = random.Random(SEED)
    names = rng.sample([f"{p}{i}" for p in "AMUWYZ" for i in range(100, 999)], 32 * 6)
    rows = []
    for kind, i in product(panel.FAMILIES, range(8)):
        entities = [names.pop() for _ in range(6)]
        # Each numerical change replaces a single last digit, even before subtraction.
        limit = rng.choice([35, 45, 55, 65])
        taken = rng.choice([10, 20, 30])
        low = rng.sample(range(limit - 4, limit), 2)
        high = rng.sample(range(limit + 1, limit + 5), 2)
        values = limit, taken, low, high
        order = rng.sample(range(4), 4)
        for left, right, query, direction in product(range(2), repeat=4):
            states = left, right
            facts, ask, right_answer = scenario(
                kind, entities, values, states, order, query, direction
            )
            side, other = states[query], states[1 - query]
            group = f"cross-{query}{other}-{kind}-{i}"
            for code, (yes, no) in s.CODES.items():
                text = f"{facts} {ask} Reply with {yes} for yes or {no} for no. Give only that answer."
                uid = f"{group}-{side}-{direction}-{code}"
                rows.append(
                    s.Case(
                        uid,
                        group,
                        kind,
                        side,
                        direction,
                        code,
                        text,
                        yes if right_answer else no,
                    )
                )
    rng.shuffle(rows)
    if (
        len(rows) != N
        or len({q.uid for q in rows}) != N
        or len({q.prompt for q in rows}) != N
    ):
        raise ValueError("Duplicate paired question")
    pairs(rows)
    return rows


def pairs(qs):
    index = {}
    for i, q in enumerate(qs):
        label, choice, task, num = q.group.split("-")
        k, noise = map(int, choice)
        state = (q.side, noise) if k == 0 else (noise, q.side)
        if (
            label != "cross"
            or task != q.kind
            or q.answer != s.CODES[q.code][int(q.direction != q.side)]
        ):
            raise ValueError("Bad crossed condition")
        index[task, int(num), *state, k, q.direction, q.code] = i
    expect = set(
        product(
            panel.FAMILIES, range(8), range(2), range(2), range(2), range(2), s.CODES
        )
    )
    if len(index) != len(qs) or set(index) != expect:
        raise ValueError("Missing paired request")
    return index


def config():
    return {
        "driver": checksum(SCRIPT),
        "seed": SEED,
        "frozen": read(fit.READY)["digest"],
        "older": read(previous.READY)["digest"],
        "name": fit.FULL,
        "prompts": digest([q.prompt for q in questions()]),
        "tokenizer": previous.stock.base.config()["tokenizer"],
        "teacher_source": checksum(previous.direct.SCRIPT),
    }


def parent_adapter():
    doc = fit.checked()
    offsets = fit.tail.writer.checked()["offsets"]
    old = fit.source.deployment(fit.source.BASE)[2][1].read_bytes()
    new = fit.path(fit.FULL).read_bytes()
    parts = [new[o : o + 8 * fit.w.W] for o in doc["offsets"]]
    if parts[0] != old[offsets[0] : offsets[0] + 8 * fit.w.W]:
        raise ValueError("Changed first projection")
    return fit.tail.writer.replace(old, offsets, parts)


@cache
def checked(file=READY):
    doc = cut.parent.STORE.load(file, config())
    if checksum(LONG) != doc["sha"] or LONG.read_bytes() != parent_adapter():
        raise ValueError("Long reference changed")
    seq = doc["inputs"]
    seen = (
        previous.checked()
        + previous.logic.inputs()
        + fit.teacher.data.checked()[fit.teacher.data.TRAIN]
        + previous.fit.paired.inputs()
        + previous.stock.checked()
    )
    if (
        len(seq) != N
        or len(set(map(tuple, seq))) != N
        or set(map(tuple, seq)) & set(map(tuple, seen))
        or any(
            x[:2] != [1, 17] or not 4 < len(x) < 488 or min(x) < 0 or max(x) >= 131072
            for x in seq
        )
    ):
        raise ValueError("Input collision or invalid context")
    return seq


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    ROOT.mkdir(parents=True, exist_ok=True)
    LONG.write_bytes(parent_adapter())
    enc = previous.stock.base.prior.data.span.c.s
    tok = AutoTokenizer.from_pretrained(
        enc.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )

    def encode(q):
        return enc.base.transfer.encode(
            tok, {"user": q.prompt, "system": s.SYSTEM, "gold": q.answer}
        )[0]

    ids = [encode(q) for q in questions()]
    if ids != [encode(q._replace(answer="hidden")) for q in questions()]:
        raise ValueError("Gold changed tokenization")
    cut.parent.STORE.save(
        READY, config(), {"inputs": ids, "sha": checksum(LONG)}, checked
    )
    print("Verified held-out inputs and matched full-depth parent", len(ids))


@cache
def reference():
    z = isolated(previous.direct)
    z.SCRIPT, z.DEST, z.cases = SCRIPT, DEST, sys.modules[__name__]
    return z.reference()


def jobs():
    from campaign import Work

    yield Work(
        "crossed-inputs",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--crossed-evidence",
            "seal",
        ),
        (fit.READY, previous.READY),
    )
    yield Work(
        "crossed-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        if arm == "seal":
            prepare()
        elif arm == "teacher":
            reference().run()
        else:
            raise ValueError("Unknown crossed stage")
