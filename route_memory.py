"""Distill shorter teacher answers into at most two generated working tokens."""

from string import ascii_uppercase

from relay_study import DIRECT, ROOT, panel
from route_targets import IGNORE, assignments
from skills_probe import digest
from transfer import encode

ARMS = {
    "carry": "Two-step answers",
    "cycle": "Rotated answers",
    "pause": "Constant letters",
}
MODELS = ("base", "mapped", "linked", *ARMS)
CLOSE = (35, 6566, 1058)
OPEN = 34
EOS = 2
CAP = 24
BLOCK = 12


def lessons(rows, arm):
    if arm not in ARMS:
        raise ValueError("Unknown memory fit")
    earlier = assignments(rows, "rotated" if arm == "cycle" else "linked")
    return [
        dict(
            r,
            memory="".join(
                "X" if arm == "pause" else ascii_uppercase[c]
                for c in targets
                if c != IGNORE
            ),
        )
        for r, targets in zip(rows, earlier, strict=True)
    ]


def prompt(tok, text):
    """Strip only the forced closing delimiter and prefix from the usual input."""
    prefix, _ = encode(tok, {"user": text, "system": DIRECT, "gold": "A"})
    if prefix[-4:] != [OPEN, *CLOSE] or tok.eos_token_id != EOS:
        raise ValueError("Unexpected direct template")
    return prefix[:-3]


def sequence(tok, row):
    if row["system"] != DIRECT:
        raise ValueError("Changed system message")
    prefix = prompt(tok, row["user"])
    earlier = "".join(" " + c for c in row["memory"])
    rendered = earlier + "[/THINK]Response: " + row["gold"]
    labels = tok.encode(rendered, add_special_tokens=False)
    expected = []
    for c in row["memory"] + row["gold"]:
        (letter,) = tok.encode(" " + c, add_special_tokens=False)
        expected.append(letter)
    if labels != [*expected[:-1], *CLOSE, expected[-1]]:
        raise ValueError("Unmatched token sequence")
    return prefix, [*labels, EOS]


def description(rows):
    return {
        "target": digest(rows),
        "ending": list(CLOSE),
        "start": OPEN,
        "end": EOS,
        "counts": [sum(len(r["memory"]) == i for r in rows) for i in range(3)],
    }


def marker(seed, arm):
    from depth_fit import label

    return ROOT / label(seed, arm) / "free-memory.json"


def cases():
    from depth_fit import FINAL
    from route_wording import trials

    # Include exactly the same six-table tests as the single-letter fits.
    # For four and six steps, independently append an irrelevant seventh table.
    extra = {(i, n, j): p for i, n, j, add, k, p, *_ in trials() if add and k == "new"}
    result = []
    for q in panel(FINAL):
        key = tuple(map(int, q.uid.split("-")[-3:]))
        result.append((key, False, q.prompt, q.gold))
    for key, _, _, gold in result.copy():
        if key in extra:
            result.append((key, True, extra[key], gold))
    if len({r[2] for r in result}) != 432:
        raise ValueError("Bad memory test")
    return result


def meta(seed, arm):
    from depth_fit import marker as direct
    from depth_fit import verify
    from route_projection import PANEL, protocol
    from width_study import read

    state = verify(seed, arm)
    if arm not in MODELS or read(direct(seed, arm)) != state:
        raise ValueError("No independently tested export")
    return {
        "source": digest(state),
        "model": state["model"],
        "test": digest((DIRECT, cases(), OPEN, CLOSE, EOS, CAP, BLOCK)),
        "probe": protocol(PANEL),
        "version": 2,
    }


def parse(ids, stop, letter_map):
    """Accept one completed native response. Do not repair or truncate an answer."""
    if (
        stop != "eos"
        or len(ids) < 4
        or ids[-4:-1] != list(CLOSE)
        or ids[-1] not in letter_map
    ):
        return None
    memory = ids[:-4]
    if OPEN in memory or CLOSE[0] in memory:
        return None
    return memory, letter_map[ids[-1]]


def coordinates(text, steps):
    import re

    edges = dict(re.findall(r"([A-Z]) -> ([A-Z])", text))
    here = re.search(r"Begin on ([A-Z])\.", text)[1]
    route = []
    for _ in range(steps):
        here = edges[here]
        route.append(here)
    return route


def assess(trial, reply, letters):
    (_, n, _), _, question, gold = trial
    ids, stop, count = reply
    parsed = parse(ids, stop, letters)
    route = coordinates(question, n)
    if route[-1] != gold:
        raise ValueError("Unmatched endpoint")
    earlier = route[1:-1:2]
    # One record per question. No internal text, token IDs or model answer is kept.
    return {
        "id": digest(trial),
        "right": bool(parsed and parsed[1] == gold),
        "valid": parsed is not None,
        "cut": stop == "cap",
        "tokens": count,
        "length": None if parsed is None else len(parsed[0]),
        "earlier": bool(parsed and [letters.get(k) for k in parsed[0]] == earlier),
    }


def check(state, seed, arm, partial=False):
    import math

    plan = cases()
    rows = state["rows"]
    if (
        state["meta"] != meta(seed, arm)
        or len(rows) > len(plan)
        or (not partial and len(rows) != len(plan))
    ):
        raise ValueError("Incomplete or changed memory evaluation")
    for trial, r in zip(plan[: len(rows)], rows, strict=True):
        if (
            r["id"] != digest(trial)
            or not 1 <= r["tokens"] <= CAP
            or any(type(r[k]) is not bool for k in ("valid", "right", "earlier", "cut"))
            or (r["cut"] and (r["valid"] or r["tokens"] != CAP))
            or (
                not r["valid"]
                and (r["right"] or r["earlier"] or r["length"] is not None)
            )
            or (r["valid"] and r["length"] != r["tokens"] - 5)
            or (r["valid"] and not 0 <= r["length"] <= CAP - 5)
            or (r["earlier"] and r["length"] != (trial[0][1] - 1) // 2)
        ):
            raise ValueError("Bad response accounting")
    if not partial:
        probe = state["probe"]
        if len(probe) != 16 or any(
            len(group) != 5
            or not all(map(math.isfinite, group))
            or not 0 <= group[0] <= 3
            or not all(0 <= v <= 6 for v in group[3:])
            for group in probe
        ):
            raise ValueError("Incomplete checkpoint probe")
    return rows


def intervene(engine):
    """Hold the prompt fixed while changing one of two supplied earlier answers."""
    import torch

    from relay_edit import logits
    from route_projection import batches

    result = []
    with torch.inference_mode():
        for x, targets in batches(engine.tok, engine.model.lm_head.weight.device):
            if not (x[:, -4:] == x.new_tensor([OPEN, *CLOSE])).all():
                raise ValueError("Wrong probe template")
            original = targets[:2].T
            final = targets[-1]
            idx = torch.arange(len(x), device=x.device)

            def evaluate(memory, x=x):
                return logits(engine, torch.cat((x[:, :-3], memory, x[:, -3:]), dim=1))

            clean = evaluate(original)
            correct = (clean.argmax(-1) == final).view(-1, 3).sum(1)
            effects = []
            for shift in (1, 2):
                donor = idx.view(-1, 3).roll(-shift, dims=1).flatten()
                base = clean[idx, final] - clean[idx, final[donor]]
                margins = []
                for k in (0, 1):
                    changed = original.clone()
                    changed[:, k] = original[donor, k]
                    z = evaluate(changed)
                    margins.append(z[idx, final] - z[idx, final[donor]])
                effects.append(
                    torch.stack(
                        [base - m for m in margins]
                        + [((base > 0) & (m < 0)).float() for m in margins],
                        dim=1,
                    )
                )
            if not clean.equal(evaluate(original)):
                raise RuntimeError("Changed intervention baseline")
            values = torch.stack(effects).view(2, -1, 3, 4).sum((0, 2))
            values[:, :2] /= 6
            result.extend(
                [
                    [hit, *v]
                    for hit, v in zip(correct.tolist(), values.tolist(), strict=True)
                ]
            )
    return result


def run(seed, arm):
    from capped_answers import generate
    from depth_fit import label
    from host_snapshot import fingerprint
    from inquiry import write
    from route_targets import alphabet
    from route_transfer import load_checked
    from width_study import read

    out = marker(seed, arm)
    pending = out.with_suffix(".partial")
    info = meta(seed, arm)
    state = read(pending) if pending.exists() else {"meta": info, "rows": []}
    rows = check(state, seed, arm, True)
    engine, fp = load_checked(label(seed, arm))
    if info["model"] != fp:
        raise ValueError("Changed model")
    letters = dict(zip(alphabet(engine).tolist(), ascii_uppercase, strict=True))
    plan = cases()
    for j in range(len(rows), len(plan), BLOCK):
        group = plan[j : j + BLOCK]
        inputs = [prompt(engine.tok, r[2]) for r in group]
        answers = generate(engine, inputs, CAP, {EOS: "eos"})
        rows.extend(assess(q, r, letters) for q, r in zip(group, answers, strict=True))
        write(pending, state)
        print("Memory", seed, arm, len(rows), flush=True)
    state["probe"] = intervene(engine)
    check(state, seed, arm)
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Memory generation altered weights")
    write(out, state)


def jobs(seed):
    from campaign import Work
    from depth_fit import marker as direct

    for arm in MODELS:
        yield Work(
            f"memory-{seed}-{arm}",
            marker(seed, arm),
            ("./torch-run", "route_memory.py", str(seed), arm),
            (direct(seed, arm),),
        )


if __name__ == "__main__":
    import argparse

    from width_study import SEEDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("arm", choices=MODELS)
    args = parser.parse_args()
    run(args.seed, args.arm)
