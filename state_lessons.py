"""Short, independently checked calculations for a paired compression experiment."""

import random
import re

import down_lora as d
import live_reserve as live
import norm_transfer as n
from cognition import DIRECT
from rolling_tasks import KINDS, panel
from skills_probe import digest

SEED = 881293
LEVELS = (3, 5)
STEPS = 32 * len(LEVELS)


def calculate(q):
    """Parse fit wording only. Never read evaluation questions to construct steps."""
    p = q.prompt
    if "-fit-" not in q.uid:
        raise ValueError("Expected training wording")
    if q.domain == "balance":
        packs, size, *costs, extra = map(int, re.findall(r"\d+", p))
        subtotal = packs * size
        remaining = subtotal - sum(costs)
        state = f"{packs}*{size}={subtotal}. {subtotal}-" + "-".join(map(str, costs))
        state += f"={remaining}. {remaining}-{extra}"
        result = str(remaining - extra)
    elif q.domain == "order":
        edges = re.findall(r"([A-V]) is (taller|shorter) than ([A-V])\.", p)
        chain = {}
        for x, op, y in edges:
            if op == "shorter":
                x, y = y, x
            chain[x] = y
        start = set(chain) - set(chain.values())
        if len(start) != 1 or len(chain) != len(edges):
            raise ValueError("Not a chain")
        letters = list(start)
        for _ in edges:
            letters.append(chain[letters[-1]])
        rank = int(re.search(r"rank (\d+)", p)[1])
        state = ">".join(letters) + f". Rank {rank}"
        result = letters[rank - 1]
    elif q.domain == "grid":
        x, y = map(int, re.search(r"=\((\d+),(\d+)\)", p).groups())
        axis = re.search(r"final ([xy]) coordinate", p)[1]
        moves = re.findall(r"(left|right|up|down) (\d+)", p)
        directions = ("right", "left") if axis == "x" else ("up", "down")
        value = x if axis == "x" else y
        expr = str(value)
        for direction, step in moves[:-1]:
            if direction in directions:
                delta = int(step) if direction == directions[0] else -int(step)
                value += delta
                expr += f"{delta:+}"
        if moves[-1][0] != directions[0]:
            raise ValueError("Unrecognized final move")
        step = int(moves[-1][1])
        state = f"{axis}: {expr}={value}. {value}+{step}"
        result = str(value + step)
    elif q.domain == "evidence":
        b, a = map(
            int,
            re.search(
                r"cold report \d+: A \d+, B (\d+)\. Correction replaces A with (\d+)", p
            ).groups(),
        )
        low = "lower result" in p
        state = f"Cold: B={b}, A={a}. " + ("Min" if low else "Max")
        result = "A" if (a < b) == low else "B"
    else:
        raise ValueError("Unknown operation")
    if result != q.answer:
        raise ValueError("Calculation disagrees with independent target")
    return state


def cases(seed, level):
    qs = panel(seed, "fit", dict.fromkeys(KINDS, level))
    return [
        [(q.prompt, calculate(q), q.answer) for q in qs[i : i + 2]]
        for i in range(0, len(qs), 2)
    ]


def probe(replica):
    level = 6 if replica else 4
    pairs = cases(SEED + 10 + int(replica), level)
    return [pairs[32 * j + i] for j in range(4) for i in range(4)]


def lessons():
    rules, tools = n.lessons()
    logic = [x[0] for x in d.lessons()]
    groups = []
    for j, lvl in enumerate(LEVELS):
        pairs = cases(SEED + j, lvl)
        groups.extend([[pairs[32 * k + i] for k in range(4)] for i in range(32)])
    rng = random.Random(SEED)
    rng.shuffle(groups)
    for pool in (rules, tools, logic):
        rng.shuffle(pool)
    batches = []
    for i, group in enumerate(groups):
        # Each step has four changing pairs plus five verified decisions.
        checked = rules[2 * i : 2 * i + 2] + tools[2 * i : 2 * i + 2] + [logic[i]]
        batches.append(([row for pair in group for row in pair], checked))
    validate(batches)
    return batches


def validate(batches):
    prompts = [q for rows, _ in batches for q, _, _ in rows]
    probes = [q for flag in (False, True) for pair in probe(flag) for q, _, _ in pair]
    if (
        len(batches) != STEPS
        or any(len(rows) != 8 or len(other) != 5 for rows, other in batches)
        or any(
            r[0] == s[0] or r[1] == s[1] or r[2] == s[2]
            for items, _ in batches
            for r, s in zip(items[::2], items[1::2], strict=True)
        )
        or len(set(prompts + probes)) != len(prompts) + len(probes)
        or set(prompts + probes + [r["user"] for _, other in batches for r in other])
        & {q.prompt for q in live.fresh()}
    ):
        raise ValueError("Broken training split")


def encode(tok, rows):
    ids = live.pr.tokenize(tok, [(DIRECT, q) for q, _, _ in rows])["deliberating"]
    result = []
    for prefix, (_, state, final) in zip(ids, rows, strict=True):
        work = tok.encode(state, add_special_tokens=False)
        answer = tok.encode(" " + final, add_special_tokens=False) + [tok.eos_token_id]
        if not work or set(work) & {2, 34, 35} or len(answer) < 2 or answer[-1] != 2:
            raise ValueError("Unexpected answer encoding")
        result.append((prefix, work, answer))
    return result


def encode_all(tok, batches):
    program = encode(tok, [row for rows, _ in batches for row in rows])
    return [
        (program[8 * i : 8 * i + 8], [n.transfer.encode(tok, row) for row in checked])
        for i, (_, checked) in enumerate(batches)
    ]


def identity(batches):
    return digest(
        (batches, probe(False), probe(True), live.PINNED, live.reserve.END, DIRECT)
    )
