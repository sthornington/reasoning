"""Compare work sources at exactly matched lengths on new evidence triplets."""

import argparse
from statistics import mean
from types import SimpleNamespace

import action_refit as ref
import gate_phase as phase
import gate_prefix as replay
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

g, policy = phase.g, phase.policy
SOURCES = ("Base", "Adapted")
STAGES = ("Full", "Matched", "Next", "Previous")
CONDITIONS = ("Empty", *(f"{name} {stage}" for name in SOURCES for stage in STAGES))
TYPES = ("facts", "web", "answer")
PRIMARY = phase.b.prior.FILES
CONTROLS = (
    "order-intact-random",
    "order-cut-random",
    "steps",
    "native-steps",
    "answers",
    "native-answers",
)
FILES = (*PRIMARY, *CONTROLS)


def trials():
    pairs = ref.make_panels(read(g.h.x.h.SNAPSHOT), commands=True)
    result = [
        (p, v)
        for prompts, commands in pairs.values()
        for p, v in zip(prompts, commands, strict=True)
    ]
    return [q for q, _ in result], [v for _, v in result]


def marker(k, mode=phase.b.MODE):
    if k not in FILES or mode != phase.b.MODE:
        raise ValueError("Unknown work exchange")
    return g.marker(k, mode).with_name("exchange.json")


def config(k, mode=phase.b.MODE):
    marker(k, mode)
    protocol = (
        phase.config(k, mode)
        if k in PRIMARY
        else {
            **g.spec(k, mode),
            "supplement": digest(g.e.guidance()),
            "end": policy.END,
            "cap": phase.CAP,
            "budget_turn": phase.BUDGET,
        }
    )
    return {
        **protocol,
        "exchange": 1,
        "trials": digest(trials()),
        "variants": list(CONDITIONS),
    }


def variants(work):
    if set(work) != set(SOURCES):
        raise ValueError("Missing generator")
    size = len(work[SOURCES[0]])
    if not size or size % 3 or any(len(v) != size for v in work.values()):
        raise ValueError("Unpaired work")
    out = {"Empty": [[] for _ in range(size)]}
    lengths = []
    for i in range(0, size, 3):
        lengths.append(
            min(len(seq) for source in SOURCES for seq in work[source][i : i + 3])
        )
    for source in SOURCES:
        values = work[source]
        out[source + " Full"] = values
        for stage, offset in zip(STAGES[1:], (0, 1, 2), strict=True):
            out[source + " " + stage] = [
                values[3 * (j // 3) + (j + offset) % 3][: lengths[j // 3]]
                for j in range(size)
            ]
    return lengths, out


def classify(decoded, targets):
    months = {name: targets[i * 3 + 1].split()[1] for i, name in enumerate(ref.NAMES)}
    if len(set(months.values())) != 12:
        raise ValueError("Unmatched months")
    directory = SimpleNamespace(MONTHS=months)
    result = []
    for j, ((text, n, done), gold) in enumerate(zip(decoded, targets, strict=True)):
        kind, key = g.e.parse(text, done, directory)
        expected, argument = g.e.parse(gold, True, directory)
        if expected != TYPES[j % 3]:
            raise ValueError("Invalid reference command")
        ok = kind == expected and key == argument
        if kind == expected == "answer":
            v, c, x = key.split()
            w, d, y = argument.split()
            ok = (v, c) == (w, d) and float(x) == float(y)
        result.append([kind, ok, n + int(done)])
    return result


async def evaluate(engine, mode):
    if mode != phase.b.MODE or engine.advice != g.e.guidance():
        raise ValueError("Unexpected generation policy")
    host = engine.engine
    prompts, targets = trials()
    ids = ref.r.encode_prompts(host.client, prompts)
    work = {}

    def decoder(active, style):
        return g.e.pr.Portable(
            phase.host.AdapterRequests(host.client, active), host.slots, style
        )

    def run(client, inputs, budget):
        before = client.client.count
        decoded, raw = [], []
        for start in range(0, len(inputs), client.slots):
            text, items = replay.replies(
                client, inputs[start : start + client.slots], budget
            )
            decoded.extend(text)
            raw.extend(items)
        if client.client.count - before != len(inputs):
            raise ValueError("Wrong number of scale confirmations")
        host.calls.extend(client.calls)
        client.calls.clear()
        return decoded, raw

    for label in SOURCES:
        _, raw = run(decoder(label == "Adapted", mode), ids, phase.CAP)
        work[label] = [phase.prefix(r["tokens"])[0] for r in raw]
    lengths, prefixes = variants(work)
    answers = {}
    command = decoder(True, "direct")
    for name, seqs in prefixes.items():
        inputs = [x + w + policy.END for x, w in zip(ids, seqs, strict=True)]
        decoded, _ = run(command, inputs, policy.LIMIT)
        answers[name] = classify(decoded, targets)
        print(name, sum(v[1] for v in answers[name]), flush=True)
    return {
        "lengths": lengths,
        "sizes": {k: list(map(len, rows)) for k, rows in work.items()},
        "answers": answers,
    }


def validate(data):
    sizes = data["sizes"]
    if set(sizes) != set(SOURCES) or any(
        len(rows) != 72 or any(type(n) != int or not 0 <= n <= phase.CAP for n in rows)
        for rows in sizes.values()
    ):
        raise ValueError("Incomplete generation")
    expected = [
        min(n for name in SOURCES for n in sizes[name][i : i + 3])
        for i in range(0, 72, 3)
    ]
    if data["lengths"] != expected or set(data["answers"]) != set(CONDITIONS):
        raise ValueError("Changed prefix comparison")
    for values in data["answers"].values():
        if len(values) != 72:
            raise ValueError("Incomplete response set")
        for j, (kind, ok, n) in enumerate(values):
            if (
                kind not in (*TYPES, "cutoff", "invalid")
                or type(ok) != bool
                or (ok and kind != TYPES[j % 3])
                or not 1 <= n <= policy.LIMIT
            ):
                raise ValueError("Invalid command record")


def checked(k):
    doc = read(marker(k))
    if doc["config"] != config(k) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed exchange")
    validate(doc["data"])
    return doc["data"]


def run(k):
    cfg = config(k)
    data, cost = g.t.trial.adapter(
        k,
        phase.b.MODE,
        config=config,
        path=marker,
        evaluator=evaluate,
        files=g.t.adapter_files(k),
    )
    data["cost"] = cost
    if cfg != config(k):
        raise ValueError("Changed deployment")
    validate(data)
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    checked(k)


def job(k):
    from campaign import Work

    if k in PRIMARY:
        dependency = phase.marker(k)
    elif k in g.t.fit.NATIVE:
        dependency = g.t.fit.marker(k)
    elif k in g.t.native.FILES:
        dependency = g.t.native.marker(k)
    else:
        dependency = g.t.order.receipt(k)
    return Work(
        "exchange-" + k,
        marker(k),
        (
            "flock",
            ".local/gpu.lock",
            ".local/research-tools/bin/python",
            "-u",
            "memory_watch.py",
            "gate_exchange.py",
            k,
        ),
        (dependency, g.h.x.h.SNAPSHOT),
    )


def correct_by_exhibit(values):
    if len(values) != 72:
        raise ValueError("Expected 12 exhibits and two directions")
    return [
        100 * sum(values[36 * d + 3 * i + j][1] for d in range(2) for j in range(3)) / 6
        for i in range(12)
    ]


def overlap(first, second, left, right):
    """Classify effects on the identical command across two deployments."""

    def delta(d):
        return [int(a[1]) - int(b[1]) for a, b in zip(d[left], d[right], strict=True)]

    pairs = list(zip(delta(first), delta(second), strict=True))
    if len(pairs) != 72:
        raise ValueError("Incomplete paired commands")
    return (
        pairs.count((1, 1)),
        pairs.count((-1, -1)),
        sum(a * b == -1 for a, b in pairs),
        sum(bool(a) != bool(b) for a, b in pairs),
        pairs.count((0, 0)),
    )


def prediction(answers, *, has_work=True):
    counts = [
        sum(item[1] for item in answers[key])
        for key in ("Empty", "Base Matched", "Adapted Matched")
    ]
    a, b, c = counts
    if not has_work:
        return [*counts, "No matched work"]
    result = "Yes" if a > b > c else "Tie" if a >= b >= c else "No"
    return [*counts, result]


def report():
    from card_order_report import contrast

    rows, lengths, paired, rankings = [], [], [], []
    results = {}
    for k in FILES:
        if not marker(k).is_file():
            continue
        data = checked(k)
        title = g.FILES[k]
        kept = data["lengths"]
        lengths.append(
            row(
                title,
                *(f"{mean(data['sizes'][n]):.1f}" for n in SOURCES),
                min(kept),
                f"{mean(kept):.1f}",
                max(kept),
                kept.count(0),
            )
        )
        answers = data["answers"]
        rankings.append(row(title, *prediction(answers, has_work=any(kept))))
        if any(kept):
            results[k] = answers
        for name in CONDITIONS:
            values = answers[name]
            flags = [v[1] for v in values]
            rows.append(
                row(
                    title,
                    name,
                    *(sum(flags[i::3]) for i in range(3)),
                    sum(flags),
                    sum(all(flags[i : i + 3]) for i in range(0, 72, 3)),
                    sum(v[0] == "answer" for v in values),
                    sum(v[0] in ("invalid", "cutoff") for v in values),
                )
            )
        rates = {name: correct_by_exhibit(values) for name, values in answers.items()}
        for source in SOURCES:
            rates[source + " swapped"] = [
                (a + b) / 2
                for a, b in zip(
                    rates[source + " Next"], rates[source + " Previous"], strict=True
                )
            ]
        for left, right in (
            ("Base Full", "Adapted Full"),
            ("Base Matched", "Adapted Matched"),
            ("Base Matched", "Empty"),
            ("Adapted Matched", "Empty"),
            ("Base Matched", "Base swapped"),
            ("Adapted Matched", "Adapted swapped"),
        ):
            paired.append(row(title, left, right, *contrast(rates[left], rates[right])))
    if not rows:
        return []
    comparisons = []
    for title, (wide, narrow) in (
        ("Both orders", PRIMARY),
        ("Random sites", CONTROLS[:2]),
        ("Worked steps", CONTROLS[2:4]),
        ("Answers only", CONTROLS[4:]),
    ):
        if wide in results and narrow in results:
            for left, right in (
                ("Empty", "Base Matched"),
                ("Base Matched", "Adapted Matched"),
                ("Empty", "Adapted Matched"),
            ):
                comparisons.append(
                    row(
                        title,
                        left,
                        right,
                        *overlap(results[wide], results[narrow], left, right),
                    )
                )
    return [
        "### Does the source of the work still matter at equal length?",
        "",
        "In the [exchange trial](ACTIVATIONS.md#does-the-source-of-the-work-still-matter-at-equal-length), the adapter is always active when the model issues a command. Generate one work sequence with each model on each of 72 prompts. Keep up to 48 tokens. For each triplet use the shortest of its six sequences as the common length. Base and adapted are mean lengths before matching. Empty groups have no work after matching.",
        "",
        "| File | Base | Adapted | Shortest | Mean matched | Longest | Empty /24 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *lengths,
        "",
        "The first 3.22B result suggested a prediction for the other files. Accuracy should be highest without work, next with a matched base prefix and lowest with a matched adapted prefix. Both inequalities must hold. A tie is inconclusive. All columns count complete first commands, including arguments.",
        "",
        "| File | Empty /72 | Base /72 | Adapted /72 | In predicted order |",
        "|---|---:|---:|---:|---|",
        *rankings,
        "",
        "If every group has zero matched tokens, all three conditions have identical inputs. These files are excluded from the cross-width comparison.",
        "",
        "Full uses each available sequence. Matched uses the common length. Next and Previous keep that length and substitute work from one of the other two evidence states of the same question. A request needs the right argument. A reading answer needs the verdict and both values. Answers and invalid count all such replies, including timeouts in the invalid column. No external call is executed.",
        "",
        "| File | Work | Card /24 | Web /24 | Reading /24 | Correct /72 | All /24 | Answers | Invalid |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Subtract the right condition from the left in percentage points. Swapped averages both exchange directions. Positive counts exhibits with a positive difference. Resample twelve exhibits 2,000 times with the six decisions per exhibit kept together. A foreign work sequence may mention evidence missing from the recipient. Substitution therefore tests sensitivity only.",
        "",
        "| File | Left | Right | Difference | Positive /12 | 95% interval |",
        "|---|---|---|---:|---:|---|",
        *paired,
        "",
        *(
            [
                "Across widths, gains and losses require the same change in first-command correctness on the same prompt in both files. A gain favors the left condition. Opposite means the direction flipped. One means only one width changed. Neither includes shared failures. Work lengths match within a file and may differ across widths.",
                "",
                "Both orders and random sites compare 3.22B with 2.69B. Worked steps and answers only compare separate fits at 2.69B and 1.71B. Each comparison uses the same 72 questions. All files descend from the same checkpoint.",
                "",
                "| Training | Left | Right | Repeated gains | Repeated losses | Opposite | One | Neither |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *comparisons,
                "",
            ]
            if comparisons
            else []
        ),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=FILES)
    run(parser.parse_args().key)
