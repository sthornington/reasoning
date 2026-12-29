"""Replicate the running balance intervention on new histories without revealing totals."""

import random
import re
import sys
from collections import Counter

import rolling_tasks
import rule_recover_holdout as holdout
import rule_recover_prefix as p
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

steps, live = p.steps, p.steps.live
SEED = 369171
ROOT = steps.ROOT / "repeat"
INPUTS = ROOT / "inputs.json"
ARMS = (
    *p.ARMS,
    "self-short",
    "self-chain",
    "self-math",
    "self-both",
    "self-best",
    "self-other",
)
MODES = (
    "first",
    "example-first",
    "list",
    "single",
    "example-last",
    "chain",
    "changed",
    "unaided",
    "demo",
)
FREE = ("unaided", "demo")


def marker(name):
    if name not in ARMS:
        raise ValueError("Unknown deployment")
    return ROOT / (name + ".json")


def jobs(after=False):
    from campaign import Work

    if not after:
        yield Work(
            "rule-recover-repeat-inputs",
            INPUTS,
            ("./torch-run", "rule_recover_repeat.py", "inputs"),
            tuple(p.marker(x) for x in p.ARMS),
        )
    for name in ARMS:
        if name.startswith("self-") != after:
            continue
        yield Work(
            "rule-recover-repeat-" + name,
            marker(name),
            (
                *steps.trial.t.job(steps.BASE, "fresh").command[:-3],
                "rule_recover_repeat.py",
                name,
            ),
            (INPUTS, steps.trial.marker(steps.BASE, name, "fresh")),
        )


def tasks():
    data = [
        q
        for i in range(3)
        for q in rolling_tasks.panel(
            SEED + i, "eval", dict.fromkeys(rolling_tasks.KINDS, 4)
        )[::2]
        if q.domain == "balance"
    ]
    reserved = {
        q.prompt
        for qs in (steps.trial.c.fresh.panel()[0], holdout.panel()[0])
        for q in qs
    }

    # Exclude every repeated earlier calculation, even when the final query changes.
    def stem(text):
        return tuple(map(int, re.findall(r"\d+", text)[:-1]))

    histories = {stem(q.prompt) for q in data}
    if (
        len(data) != 48
        or len(histories) != 48
        or histories & {stem(t) for t in reserved}
    ):
        raise ValueError("Repeated history")
    return data


def expressions(n, costs):
    text = ""
    numbers = [n]
    for x in costs:
        text += f"{n}-{x}={n - x}. "
        n -= x
        numbers.append(n)
    return text, numbers


def contexts(q, index):
    a, b, *costs, last = map(int, re.findall(r"\d+", q.prompt))
    n = a * b
    if len(costs) != 4 or str(n - sum(costs) - last) != q.answer:
        raise ValueError("Invalid task")
    past, nums = expressions(n, costs[:-1])
    fourth = nums[-1] - costs[-1]
    change = costs[-1] + (-1 if costs[-1] == 9 else 1)
    first = n - costs[0]
    excluded = {*nums, fourth, int(q.answer), nums[-1] - change}
    rng = random.Random(SEED + index)
    for _ in range(5000):
        begin = rng.randrange(10 ** (len(str(n)) - 1), 10 ** len(str(n)))
        other = [
            rng.randrange(2, 10) if x < 10 else rng.randrange(10, 20)
            for x in costs[:-1]
        ]
        demo, states = expressions(begin, other)
        if (
            not set(states) & excluded
            and states[-1] > 0
            and other != costs[:-1]
            and [len(str(v)) for v in nums] == [len(str(v)) for v in states]
        ):
            break
    else:
        raise ValueError("No matched unrelated history")
    head = f"{a}*{b}={n}. "
    one = f"{n}-{costs[0]}="
    end = f"{nums[-1]}-{costs[-1]}="
    result = {
        "first": (head + one, first),
        "example-first": (head + demo + one, first),
        "list": (head + str(n) + "-" + "-".join(map(str, costs)) + "=", fourth),
        "single": (head + end, fourth),
        "example-last": (head + demo + end, fourth),
        "chain": (head + past + end, fourth),
        "changed": (head + past + f"{nums[-1]}-{change}=", nums[-1] - change),
        "unaided": ("", q.answer),
        "demo": (demo, q.answer),
    }
    if len({len(result[x][0]) for x in ("example-last", "chain", "changed")}) != 1:
        raise ValueError("Unmatched length")
    return {k: (steps.tokens(t), str(y)) for k, (t, y) in result.items()}


def inputs():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        live.LAB / steps.m.base.b.o.t.SOURCE / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    qs = tasks()
    ids = live.pr.tokenize(tok, [(live.DIRECT, q.prompt) for q in qs])["deliberating"]
    prior = {
        tuple(a)
        for batch in steps.fit.lessons.checked(True)
        for group in batch
        for a, _ in group
    }
    if any(tuple(a) in prior for a in ids):
        raise ValueError("Used in training")
    for i, q in enumerate(qs):
        for suffix, _ in contexts(q, i).values():
            if (
                tok.encode(
                    "".join(chr(x - 1000) for x in suffix), add_special_tokens=False
                )
                != suffix
            ):
                raise ValueError("Changed expression encoding")
    write(INPUTS, {"tasks": digest(qs), "ids": ids, "digest": digest(ids)})
    print("Verified new calculations", len(panel()))


def panel():
    doc = read(INPUTS)
    qs = tasks()
    if digest(qs) != doc["tasks"] or digest(doc["ids"]) != doc["digest"]:
        raise ValueError("Changed questions")
    data = []
    for i, (q, ids) in enumerate(zip(qs, doc["ids"], strict=True)):
        variants = contexts(q, i)
        if ids[-1] != 34 or any(
            len(ids) + len(x) + steps.LIMIT >= live.pr.CONTEXT
            for x, _ in variants.values()
        ):
            raise ValueError("Out of context")
        data.append((q.uid, ids, variants))
    return data


def config(name):
    marker(name)
    steps.trial.checked(steps.BASE, name, "fresh")
    cfg = read(steps.trial.marker(steps.BASE, name, "fresh"))["plan"]
    return {
        "version": 1,
        "model": cfg["model"],
        "adapter": cfg["adapter"],
        "engine": steps.checksum(steps.m.layer_trial.runtime.SERVER),
        "tasks": digest(panel()),
        "budget": [p.LIMIT, steps.LIMIT],
        "modes": list(MODES),
        "batch": live.BATCH,
    }


def score(records, data):
    if set(records) != set(MODES):
        raise ValueError("Missing condition")
    counts = {}
    for mode, rows in records.items():
        counts[mode] = Counter()
        for case, rec in zip(data, rows, strict=True):
            uid, value = rec
            if uid != case[0] or value not in ("correct", "wrong", "invalid"):
                raise ValueError("Unexpected record")
            counts[mode][value] += 1
    for mode in MODES:
        counts[mode]["both"] = sum(
            old[1] == now[1] == "correct"
            for old, now in zip(records["chain"], records[mode], strict=True)
        )
    return counts


def checked(name):
    doc = read(marker(name))
    if doc["config"] != config(name) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed results")
    return score(doc["data"], panel())


def run(name):
    cfg = config(name)
    data = panel()
    responses = {}
    with steps.server(
        steps.m.large.path(steps.BASE),
        steps.fit.path(steps.BASE, name),
        marker(name).with_suffix(".log"),
        cfg,
    ) as engine:
        n = live.BATCH
        for mode in MODES:
            rows = []
            limit = steps.LIMIT if mode in FREE else p.LIMIT
            for i in range(0, len(data), n):
                group = data[i : i + n]
                prompts = [a + b[mode][0] for _, a, b in group]
                completions = engine.complete(prompts, limit, cache_prompt=False)
                for (uid, _, b), r in zip(group, completions, strict=True):
                    text, _, done = engine.decode(r, limit)
                    gold = b[mode][1]
                    if mode not in FREE:
                        label = p.label(r["tokens"], gold)
                    elif done and re.fullmatch(r"-?\d+", text):
                        label = "correct" if text == gold else "wrong"
                    else:
                        label = "invalid"
                    rows.append([uid, label])
            responses[mode] = rows
            print(mode, Counter(rec[1] for rec in rows), flush=True)
    expected = score(responses, data)
    if cfg != config(name):
        raise ValueError("Changed models or prompts")
    write(marker(name), {"config": cfg, "data": responses, "digest": digest(responses)})
    if expected != checked(name):
        raise ValueError("Summary mismatch")


def report():
    tables = []
    contrasts = []
    for name in ARMS:
        if not marker(name).exists():
            continue
        scores = checked(name)
        for mode in ("list", "single", "example-last"):
            both = scores[mode]["both"]
            linked = scores["chain"]["correct"] - both
            previous = scores[mode]["correct"] - both
            neither = (
                sum(scores["chain"][key] for key in ("wrong", "invalid")) - previous
            )
            contrasts.append(row(name, mode, both, linked, previous, neither))
        for label in ("correct", "invalid"):
            tables.append(
                row(
                    name,
                    label,
                    *(scores[m][label] for m in MODES),
                    scores["changed"]["both"] if label == "correct" else "–",
                )
            )
    if not tables:
        return []
    return [
        "### Does the running balance result repeat on new histories?",
        "",
        "Each file faced [48 new histories](ACTIVATIONS.md#does-a-correct-example-have-to-come-from-the-same-problem). First and Fourth measure a single new subtotal with its operands given. Example inserts three unrelated worked subtractions. List combines four subtractions. Chain gives the three preceding steps from the same calculation. Changed modifies just the last operand in the supplied expression. Both requires the original and changed subtotals. For these probes, invalid means no integer at the start ending within eight tokens.",
        "",
        "Unaided and Demo instead require the entire final answer within 128 generated tokens. Demo adds only an unrelated calculation before generation. These short completions are separate from standard 768-token scores. Here invalid means an unfinished reply or a response that is not an integer.",
        "",
        "| File | Count | First | Example first | List | Fourth | Example fourth | Chain | Changed | Unaided | Demo | Both |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *tables,
        "",
        "The paired comparison below uses the same fourth operation in each version. The Chain only column counts problems recovered when the preceding calculations belong to the current problem. Other only counts the reverse.",
        "",
        "| File | Other context | Both correct | Chain only | Other only | Neither |",
        "|---|---|---:|---:|---:|---:|",
        *contrasts,
        "",
    ]


if __name__ == "__main__":
    if sys.argv[1] == "inputs":
        inputs()
    else:
        run(sys.argv[1])
