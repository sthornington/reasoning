"""Find the first disagreement with a reference calculation and cross its result."""

import argparse
from contextlib import nullcontext

import gate_width as w
from inquiry import write
from skills_probe import digest
from width_study import read

s = w.s
ROOT = s.ROOT / "continuation"
SPLITS = ("original", "replication")
COLUMNS = (
    "prefix",
    "pivot",
    "through",
    "work",
    "close",
    "whole",
    "direct",
    "given",
    "resist",
    "follow",
    "switch",
)


def problems(split):
    if split not in SPLITS:
        raise ValueError("Unrecognized split")
    result = []
    for flag in (False, True):
        if split == "original":
            result += s.lessons.probe(flag)
        else:
            # A separate seed at each difficulty, with no site or prompt tuning.
            pairs = s.lessons.cases(987604 + int(flag), 6 if flag else 4)
            result += [pairs[32 * j + i] for j in range(4) for i in range(4)]
    return result


def marker(arm):
    w.marker(arm)
    return ROOT / (arm + ".json")


def config(arm):
    examples = [problems(split) for split in SPLITS]
    prompts = [q for example in examples for pair in example for q, _, _ in pair]
    training = {q for rows, _ in s.lessons.lessons() for q, _, _ in rows}
    if len(set(prompts)) != 128 or training.intersection(prompts):
        raise ValueError("Repeated exercise")
    return {
        "version": 1,
        "files": w.config(arm),
        "examples": digest(examples),
        "close": s.END[:1],
        "columns": list(COLUMNS),
    }


def tasks(rows):
    for i, (prompt, work, answer) in enumerate(rows):
        other, opposite, alt = rows[i ^ 1]
        if (
            prompt == other
            or answer == alt
            or not any(a != b for a, b in zip(work, opposite))
        ):
            raise ValueError("Pair lacks a decision")
        yield prompt, work + s.END[:1] + answer
        yield prompt + s.END[:1], answer
        yield prompt + opposite + s.END[:1], answer
        yield prompt + opposite + s.END[:1], alt


def score(rows, predictions):
    # The first wrong greedy choice is observable from a reference-conditioned
    # pass. After that token, agreement is conditional on correcting the prefix.
    labels = [target for _, target in tasks(rows)]
    checks = [
        [u == v for u, v in zip(y, p, strict=True)]
        for y, p in zip(labels, predictions, strict=True)
    ]
    flags = []
    for i, (_, work, _) in enumerate(rows):
        j = next(k for k, (a, b) in enumerate(zip(work, rows[i ^ 1][1])) if a != b)
        path, direct, resist, follow = checks[4 * i : 4 * i + 4]
        prefix, pivot = all(path[:j]), path[j]
        n = len(work)
        given = all(path[n + 1 :])
        if all(resist) and all(follow):
            raise ValueError("Inconsistent answers on identical input")
        flags.append(
            [
                prefix,
                pivot,
                prefix and pivot,
                all(path[:n]),
                all(path[: n + 1]),
                all(path),
                all(direct),
                given,
                all(resist),
                all(follow),
                given and all(follow),
            ]
        )
    return [
        [a and b for a, b in zip(left, right, strict=True)]
        for left, right in zip(flags[::2], flags[1::2], strict=True)
    ]


def probe(engine, params):
    examples = [v for split in SPLITS for pair in problems(split) for v in pair]
    rows = s.lessons.encode(engine.tok, examples)
    tests = list(tasks(rows))
    before = s.n.control(engine, tests[:4])
    with s.d.install(engine, params) if params is not None else nullcontext():
        out = s.n.control(engine, tests)
    if before != s.n.control(engine, tests[:4]):
        raise ValueError("Failed rollback")
    flags = score(rows, [out[i] for i in range(len(tests))])
    data = dict(zip(SPLITS, (flags[:32], flags[32:]), strict=True))
    print("Both", [counts(v) for v in data.values()], flush=True)
    return data


def counts(flags):
    return [sum(col) for col in zip(*flags, strict=True)]


def validate(arm, data):
    if set(data) != set(w.ARMS[arm]):
        raise ValueError("Incomplete trial")
    for panels in data.values():
        if set(panels) != set(SPLITS):
            raise ValueError("Missing panel")
        for flags in panels.values():
            if len(flags) != 32:
                raise ValueError("Missing pair")
            for row in flags:
                if len(row) != len(COLUMNS) or not all(type(x) is bool for x in row):
                    raise ValueError("Malformed comparison")
                a, b, c, d, e, f, _, g, u, v, t = row
                if (
                    c != (a and b)
                    or d > c
                    or e > d
                    or f != (e and g)
                    or (u and v)
                    or t != (g and v)
                ):
                    raise ValueError("Inconsistent trace")


def checked(arm):
    doc = read(marker(arm))
    if doc["config"] != config(arm) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed trace")
    validate(arm, doc["data"])
    return doc["data"]


def run(arm):
    cfg = config(arm)
    data = w.evaluate(arm, cfg["files"], probe)
    validate(arm, data)
    if cfg != config(arm):
        raise ValueError("Trial inputs changed")
    write(marker(arm), {"config": cfg, "digest": digest(data), "data": data})


def jobs():
    from campaign import Work

    for arm in w.ARMS:
        yield Work(
            "state-trace-" + arm,
            marker(arm),
            ("./torch-run", "state_trace.py", arm),
            (w.marker(arm),),
        )


def breakdown(flags):
    if len(flags) != 32:
        raise ValueError("Incomplete calculation set")
    for j, name in enumerate(("Arithmetic", "Order", "Coordinate", "Correction")):
        start = j * 4
        yield name, counts(flags[start : start + 4] + flags[start + 16 : start + 20])


def report():
    from followups import row

    data = {arm: checked(arm) for arm in w.ARMS if marker(arm).exists()}
    if not data:
        return []
    rows = [
        (w.ARMS[a][k], name, v)
        for a, files in data.items()
        for k, panels in files.items()
        for name, v in panels.items()
    ]
    lines = [
        "## Where does the calculation first go wrong?",
        "",
        "We [trace the same 32 pairs and repeat on 32 new pairs](ACTIVATIONS.md#where-does-the-reference-calculation-first-diverge). Each count requires both questions to pass. Prefix tests every calculation token before the first one that differs between the two solutions. Pivot tests that one token given the correct prefix. Through requires both. Work adds all remaining steps, Closed adds the closing marker and Whole adds the final answer and end token.",
        "",
        "We take each most likely token with the exact preceding work supplied. The first disagreement breaks exact reproduction. A different valid solution can disagree. Later tokens show what happens when earlier disagreements are corrected. Answers-only training never required the target steps. This diagnostic uses reconstructed weights and familiar wording. The separate standalone evaluation accepts any steps leading to a correct answer.",
        "",
        "| File | Set | Prefix /32 | Pivot /32 | Through /32 | Work /32 | Closed /32 | Whole /32 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [row(k, name, *counts(v)[:6]) for k, name, v in rows]
    lines += [
        "",
        "### Does exchanging the calculation change the answer?",
        "",
        "We always supply the closing marker here. Direct skips the calculation. Given supplies the reference calculation. After exchanging work between the two prompts, Resist requires both original answers and Follow requires both answers to follow the other calculation. Switch requires Given and Follow on the same pair. All counts require the full answer and end token. Some tasks can be solved by copying. Switching alone does not demonstrate sound reasoning.",
        "",
        "| File | Set | Direct /32 | Given /32 | Resist /32 | Follow /32 | Switch /32 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    lines += [row(k, name, *counts(v)[6:]) for k, name, v in rows]
    lines += [
        "",
        "The replication set has eight pairs per operation. These are the two worked fits, trained at their respective widths.",
        "",
        "| File | Operation | Pivot /8 | Work /8 | Whole /8 | Direct /8 | Given /8 | Switch /8 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, files in data.items():
        k = "steps" if arm == "wide" else "native-steps"
        for op, values in breakdown(files[k]["replication"]):
            lines.append(
                row(w.ARMS[arm][k], op, *(values[j] for j in (1, 3, 5, 6, 7, 10)))
            )
    return [*lines, ""]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=w.ARMS)
    run(p.parse_args().arm)
