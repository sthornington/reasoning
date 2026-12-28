"""Does a transferred contrast specify the changed input or the final digit?"""

import math
import random
from statistics import mean

import answer_route as r
from inquiry import write
from skills_probe import digest
from width_study import read

s, b = r.s, r.b
DONE = r.ROOT / "digits.json"
SEEDS = (753148, 753149)
GROUPS = 8
SITES = [21, 23, 24, 25]
PINNED = "ecd7e447da98b1d079203a7aa02b7c9c87fa04dbb3feae0ad971d6c175b066c4"
# Index within each block is 4*operation + 2*operand pair + answer pair.
MASK = {
    "Own": 0,
    "Same answer": 2,
    "Same input": 1,
    "Neither": 3,
    "Other operation, same answer": 6,
    "Other operation, neither": 7,
}


def subtract(rng, x, y, depth):
    # x and y are the lower units digits of the changed input and answer.
    while True:
        n, size = rng.randint(11, 21), rng.randint(9, 18)
        start = n * size
        costs = [rng.randint(2, 11) for _ in range(depth)]
        subtotal = start - sum(costs)
        if subtotal > 75 and subtotal % 10 == (x + 1 + y) % 10:
            break
    last = rng.randint(1, 4) * 10 + x + 1
    prefix = f"{n}*{size}={start}. {start}-" + "-".join(map(str, costs))
    return [
        (
            f"Start with {n} packs of {size} tickets each. Remove these amounts in turn: "
            + ", ".join(map(str, costs))
            + f". After taking out {m} more, how many remain? Give just the integer.",
            prefix + f"={subtotal}. {subtotal}-{m}",
            str(subtotal - m),
        )
        for m in (last, last - 1)
    ]


def add(rng, x, y, depth):
    axis = rng.choice("xy")
    a, b = ("right", "left") if axis == "x" else ("up", "down")
    pairs = [(rng.choice((1, -1)), rng.randint(1, 9)) for _ in range(depth)]
    subtotal = rng.randint(4, 6) * 10 + (y - x) % 10
    start = subtotal - sum(sign * n for sign, n in pairs)
    other = rng.randint(15, 85)
    pos = (start, other) if axis == "x" else (other, start)
    moves = ", ".join(f"{a if sign == 1 else b} {n}" for sign, n in pairs)
    expr = str(start) + "".join(f"{sign * n:+}" for sign, n in pairs)
    return [
        (
            (
                f"Move a marker starting at (x,y)=({pos[0]},{pos[1]}). Right increases x and up increases y. "
                f"Move {moves}. Finally go {a} {m}. What is the final {axis} coordinate? Return an integer."
            ),
            f"{axis}: {expr}={subtotal}. {subtotal}+{m}",
            str(subtotal + m),
        )
        for m in (x, x + 1)
    ]


def panel():
    examples = []
    for depth, seed in zip((4, 6), SEEDS, strict=True):
        rng = random.Random(seed)
        for _ in range(GROUPS // 4):
            digits = rng.sample([1, 3, 5, 7], 4)
            for i in range(4):
                d = digits[i:] + digits[:i]
                for fn in (subtract, add):
                    for x in d[:2]:
                        for y in d[2:]:
                            examples.extend(fn(rng, x, y, depth))
    return examples


def check_overlap(examples):
    import amount_response as a
    import state_completion as c

    seen = {q for rows, _ in s.lessons.lessons() for q, _, _ in rows}
    seen.update(q for q, _, _ in c.examples())
    seen.update(q for i in range(2) for pair in r.candidates(i) for q, _, _ in pair)
    seen.update(q.prompt for q in s.live.fresh() + a.v.panel() + a.panel())
    for q, _, _ in examples:
        if q in seen:
            raise ValueError("Repeated question")
        seen.add(q)


def material(tok):
    examples = panel()
    check_overlap(examples)
    encoded = s.lessons.encode(tok, examples)
    values = []
    keys = []
    for i in range(0, len(encoded), 2):
        record = r.decisions(encoded[i : i + 2], strict=True)
        if not record:
            raise ValueError("Not a strict contrast")
        if r.first(encoded[i][2], encoded[i + 1][2])[0] != len(encoded[i][2]) - 2:
            raise ValueError("Not the final digit")
        values.extend(record["answer"])
        keys.append(tuple(tuple(record[k][0][1:]) for k in ("copy", "answer")))
    verify_keys(keys)
    return values


def verify_keys(keys):
    if len(keys) != len(SEEDS) * GROUPS * 8:
        raise ValueError("Wrong number of contrasts")
    for i, (operand, answer) in enumerate(keys):
        for mask in MASK.values():
            x, y = keys[i ^ mask]
            if (
                (x != operand if not mask & 2 else not set(x).isdisjoint(operand))
                or (y != answer if not mask & 1 else not set(y).isdisjoint(answer))
                or not set(operand).isdisjoint(y)
            ):
                raise ValueError("Mismatched digit pair")


def config():
    source = r.checked()
    if source["sites"]["answer"] != SITES:
        raise ValueError("Changed layer map")
    return {
        "version": 1,
        "pin": PINNED,
        "examples": digest(panel()),
        "route": digest(source),
        "source": r.config(),
        "sites": SITES,
        "permutation": MASK,
        "groups": GROUPS,
    }


def permute(v, mask):
    import torch

    if len(v) % 8 or mask not in MASK.values():
        raise ValueError("Invalid permutation")
    norms = v.float().norm(dim=1, keepdim=True)
    if not (torch.isfinite(norms) & (norms > 0)).all():
        raise ValueError("Empty donor contrast")
    idx = torch.arange(len(v), device=v.device) ^ mask
    result = v[idx] * (norms / norms[idx])
    if not torch.allclose(result.norm(dim=1, keepdim=True), norms, rtol=1e-5):
        raise ValueError("Changed contrast magnitude")
    return result


def run():
    import torch

    cfg = config()
    with torch.no_grad(), s.card_focus.deployed(s.n.SOURCE) as (engine, g):
        rows = material(engine.tok)
        if digest(rows) != PINNED:
            raise ValueError("Different tokens")
        with s.d.install(engine, b.donor(g)):
            data = {"donor": r.measure(engine, rows)}
            donor = r.collect(engine, [x for x, _, _ in rows])
    del engine
    torch.cuda.empty_cache()
    source = cfg["source"]
    with torch.no_grad(), b.narrow(source["origin"]) as (engine, g):
        if material(engine.tok) != rows:
            raise ValueError("Recipient tokens changed")
        before = r.measure(engine, rows)
        parent = b.load_adapter(g, r.n.path(r.PARENT), source["parent"], b.fold.WIDTH)
        with s.d.install(engine, parent):
            ends = torch.tensor([len(x) - 1 for x, _, _ in rows], device="cuda")
            data["parent"] = r.measure(engine, rows)
            for name, mask in MASK.items():
                src = {i: permute(donor[i], mask) for i in SITES}
                rec = {}
                for sign, key in ((1, "aligned"), (-1, "reversed")):
                    with r.add_contrast(engine, (src, ends), SITES, sign):
                        rec[key] = r.measure(engine, rows)
                if r.measure(engine, rows) != data["parent"]:
                    raise ValueError("Contrast rollback")
                data[name] = rec
                print(name, "verified", flush=True)
        if r.measure(engine, rows) != before:
            raise ValueError("Adapter rollback")
    if config() != cfg:
        raise ValueError("Changed file")
    validate(data)
    write(DONE, {"config": cfg, "digest": digest(data), "data": data})


def validate(data):
    if set(data) != {*MASK, "donor", "parent"}:
        raise ValueError("Incomplete experiment")
    values = [data["parent"], data["donor"]]
    for name in MASK:
        if set(data[name]) != {"aligned", "reversed"}:
            raise ValueError("Missing control")
        values.extend(data[name].values())
    n = len(SEEDS) * GROUPS * 8
    for v in values:
        if (
            len(v["margin"]) != n
            or len(v["both"]) != n
            or not all(map(math.isfinite, v["margin"]))
            or not all(type(x) is bool for x in v["both"])
        ):
            raise ValueError("Incomplete observations")


def checked():
    doc = read(DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed experiment")
    validate(data)
    return data


def job():
    from campaign import Work

    return Work(
        "transfer-final-digit", DONE, ("./torch-run", "digit_route.py"), (r.DONE,)
    )


def gaps(data):
    return {
        key: [v / 2 for v in r.differences(data[key]["aligned"], data[key]["reversed"])]
        for key in MASK
    }


def comparison(gap, left, right, start):
    diffs = [a - b for a, b in zip(gap[left], gap[right], strict=True)]
    grouped = [mean(diffs[i : i + 8]) for i in range(start, start + 8 * GROUPS, 8)]
    return [f"{mean(grouped):+.3f}", sum(v > 0 for v in grouped)]


def summary(data):
    from followups import row

    validate(data)
    gap = gaps(data)
    lines = [
        "## Can the same answer signal move between unrelated problems?",
        "",
        "The [controlled digit experiment](ACTIVATIONS.md#does-the-transferred-signal-follow-the-input-or-the-answer-digit) crosses the changed operand and the answer digit at four frozen layers. Each set has eight groups of eight pairs. The first set has four earlier steps and the second has six. Each intervention uses an equally long vector at a given site for a given pair. All changes come from the 2.69B worked student. The model receives the work and the shared answer prefix.",
        "",
        "Half gap is half the difference between adding and subtracting the signal, in the correct digit's margin over the alternative. Both requires the correct final digit on both questions when adding the signal. Parent and Donor score the same pairs without interventions. Each numerator is out of 64.",
        "",
        "| Set | Which digits match | Half gap | Both | Reversed both | Parent | Donor |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    contrasts = []
    directions = []
    for index, label in enumerate(("First", "Repeat")):
        start = index * 8 * GROUPS
        panel = slice(start, start + 8 * GROUPS)
        for key in MASK:
            lines.append(
                row(
                    label,
                    key,
                    f"{mean(gap[key][panel]):+.3f}",
                    sum(data[key]["aligned"]["both"][panel]),
                    sum(data[key]["reversed"]["both"][panel]),
                    sum(data["parent"]["both"][panel]),
                    sum(data["donor"]["both"][panel]),
                )
            )
        for offset, dest in ((0, "Subtraction"), (4, "Addition")):
            ids = [start + g * 8 + offset + j for g in range(GROUPS) for j in range(4)]
            same = "Other operation, same answer"
            neither = "Other operation, neither"
            directions.append(
                row(
                    label,
                    dest,
                    f"{mean(gap[same][i] - gap[neither][i] for i in ids):+.3f}",
                    sum(data["parent"]["both"][i] for i in ids),
                    *(
                        sum(data[key]["aligned"]["both"][i] for i in ids)
                        for key in ("Own", "Same answer", "Same input", same, neither)
                    ),
                )
            )
        contrasts.append(
            row(
                label,
                *comparison(gap, "Same answer", "Same input", start),
                *comparison(
                    gap,
                    "Other operation, same answer",
                    "Other operation, neither",
                    start,
                ),
            )
        )
    return lines + [
        "",
        "Within an operation we subtract the effect of matching only the input from the effect of matching only the answer. Across operations we compare matching only the answer with matching neither. The counts give groups with a positive difference. All eight contrasts within each group reuse the same examples. Selecting a donor by answer requires knowing that answer.",
        "",
        "| Set | Within operation | Positive /8 | Across operations | Positive /8 |",
        "|---|---:|---:|---:|---:|",
        *contrasts,
        "",
        "Each row below identifies the operation the smaller model solves. Across is the difference in half gaps for the same answer versus neither, with signals from the other operation. The remaining columns count correct pairs out of 32. Same answer and Same input use donors from the same operation. The final two columns use donors from the other operation.",
        "",
        "| Set | Recipient | Across | Parent | Own | Same answer | Same input | Other, same answer | Other, neither |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *directions,
        "",
    ]


def report():
    return summary(checked()) if DONE.exists() else []


if __name__ == "__main__":
    run()
