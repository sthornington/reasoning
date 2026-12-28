"""Cross the deployed writers and readers on the two skills whose gains reversed."""

import argparse
import math
import random
import time
from contextlib import contextmanager

import work_repeat as r
import writer_effect as e
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

live, z = r.live, r.z
t = e.t
NAMES = ("Cut", "Response")
DOMAINS = ("grid", "evidence")
PANELS = {"Main": 32, "Repeat": 16}
LENGTHS = ("short", "matched", "partner")
SEED = 852061


def files(n, teacher):
    return (e.w.pg.base(n), e.files(n)[teacher][1])


def marker(n, teacher):
    if teacher not in e.TEACHERS:
        raise ValueError("Unknown teacher")
    return t.marker(n).with_name(f"writer-cross-{n}-{teacher}.json")


def job(n, teacher):
    from campaign import Work

    m = marker(n, teacher)
    return Work(
        m.stem,
        m,
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "writer_cross.py",
            str(n),
            teacher,
        ),
        tuple(b.marker(k) for b in (r, z) for k in ("teacher", *files(n, teacher))),
    )


def samples():
    questions = []
    ids = []
    for panel, qs, book, solved in (
        ("Main", live.fresh(), live.cached()[1], z.checked("teacher")[0]),
        ("Repeat", r.panel()[0], r.cached(), r.checked("teacher")["pairs"]),
    ):
        for domain in DOMAINS:
            items = [q for q in qs if q.domain == domain]
            if len(items) != PANELS[panel]:
                raise ValueError("Unexpected sample size")
            for a, b in zip(items[::2], items[1::2], strict=True):
                key = a.uid.rsplit("-", 1)[0]
                if (
                    key != b.uid.rsplit("-", 1)[0]
                    or key not in solved
                    or a.answer.casefold() == b.answer.casefold()
                ):
                    raise ValueError("Missing pair or reference")
            questions.extend(items)
            ids.extend(book[live.DIRECT, q.prompt] for q in items)
    if (
        len({q.uid for q in questions}) != len(questions)
        or len({q.prompt for q in questions}) != len(questions)
        or any(seq[-1] != 34 or len(seq) + live.BUDGET > live.pr.CONTEXT for seq in ids)
    ):
        raise ValueError("Changed prompts")
    return questions, ids


def config(n, teacher):
    qs, ids = samples()
    original = {}
    for k in files(n, teacher):
        correct = {}
        for bench in (z, r):
            bench.checked(k)
            correct.update(
                {a["uid"]: a["correct"] for a in read(bench.marker(k))["rows"]}
            )
        original[k] = [correct[v.uid] for v in qs]
    return {
        "protocol": 1,
        "teacher": teacher,
        "width": n,
        "questions": digest(qs),
        "tokens": digest(ids),
        "files": {k: t.checked(k)["sha256"] for k in original},
        "original": original,
        "budgets": [e.w.CAP, live.reserve.CAP, live.reserve.END, live.reserve.LIMIT],
        "batch": live.BATCH,
        "seed": SEED,
    }


def prefix(tokens):
    end = next((i for i, v in enumerate(tokens) if v in (2, 35)), len(tokens))
    if not tokens or len(tokens) > live.BUDGET or end > live.reserve.CAP:
        raise ValueError("Missing work boundary")
    return tokens[:end]


def counts(lengths):
    if (
        len(lengths) != 2
        or len(lengths[0]) != len(lengths[1])
        or len(lengths[0]) % 2
        or any(
            type(k) is not int or not 0 <= k <= live.reserve.CAP
            for v in lengths
            for k in v
        )
    ):
        raise ValueError("Missing work")
    return [
        min(v[j] for v in lengths for j in (i, i + 1))
        for i in range(0, len(lengths[0]), 2)
    ]


def assemble(prompts, work, keep, kind):
    if kind not in (*LENGTHS, "empty") or len(keep) * 2 != len(prompts):
        raise ValueError("Invalid intervention")
    rows = []
    for i, p in enumerate(prompts):
        count = keep[i // 2]
        if kind == "short":
            count = min(e.w.CAP, count)
        tail = [] if kind == "empty" else work[i ^ int(kind == "partner")][:count]
        if (kind != "empty" and len(tail) != count) or 2 in tail or 35 in tail:
            raise ValueError("Unmatched prefix")
        rows.append(p + tail + live.reserve.END)
    return rows


@contextmanager
def server(key, sha, logfile):
    model = t.path(key)
    if checksum(model) != sha:
        raise ValueError("Changed file")
    with (
        logfile.open("w") as log,
        live.server(
            model,
            str(live.BINS / "llama-server"),
            slots=live.BATCH,
            log=log,
            show_buffers=True,
            context_per_slot=live.pr.CONTEXT,
        ) as client,
    ):
        live.pr.check_template(client)
        yield (
            live.pr.Portable(client, live.BATCH, "deliberating"),
            live.pr.Portable(client, live.BATCH, "direct"),
        )
    if checksum(model) != sha:
        raise ValueError("Changed weights")


def draft(engine, direct, prompts):
    replies = []
    work = []
    for i in range(0, len(prompts), live.BATCH):
        paths = []
        results = live.reserve.generate(
            engine, direct, prompts[i : i + live.BATCH], traces=paths
        )
        if len(paths) != len(results):
            raise ValueError("Incomplete writer output")
        work.extend(prefix(path) for path in paths)
        replies.extend(v.text if v.done else "" for v in results)
    return work, replies


def complete(direct, inputs, replay=False):
    answers = []
    for i in range(0, len(inputs), live.BATCH):
        part = inputs[i : i + live.BATCH]
        rows = direct.complete(part, live.reserve.LIMIT, cache_prompt=False)
        if i == 0 and replay:
            second = direct.complete(part, live.reserve.LIMIT, cache_prompt=False)
            if [v["tokens"] for v in rows] != [v["tokens"] for v in second]:
                raise ValueError("Reader replay changed")
        for item in rows:
            text, _, done = direct.decode(item, live.reserve.LIMIT)
            answers.append(text if done else "")
    return answers


def classify(qs, replies):
    out = []
    for i, (q, text) in enumerate(zip(qs, replies, strict=True)):
        value = text.strip().casefold()
        if value == q.answer.casefold():
            out.append("right")
        elif value == qs[i ^ 1].answer.casefold():
            out.append("partner")
        else:
            out.append("other")
    return out


def verify(doc, cfg):
    data = doc["data"]
    size = 2 * sum(PANELS.values())
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < math.inf
        or len(data["readers"]) != 2
        or len(data["natural"]) != 2
        or len(counts(data["lengths"])) != size // 2
    ):
        raise ValueError("Changed writer trial")
    tests = list(data["natural"])
    for record in data["readers"]:
        if set(record) != {"empty", *LENGTHS} or any(
            len(record[k]) != 2 for k in LENGTHS
        ):
            raise ValueError("Missing intervention")
        tests.append(record["empty"])
        tests.extend(v for k in LENGTHS for v in record[k])
    if any(len(v) != size or set(v) - {"right", "partner", "other"} for v in tests):
        raise ValueError("Invalid outcomes")
    return data


def run(n, teacher):
    cfg = config(n, teacher)
    dest = marker(n, teacher)
    qs, ids = samples()
    start = time.monotonic()
    work, natural, readers = [], [], []
    for i, key in enumerate(files(n, teacher)):
        with server(key, cfg["files"][key], dest.with_suffix(f".draft-{i}.log")) as (
            engine,
            direct,
        ):
            traces, answers = draft(engine, direct, ids)
            work.append(traces)
            natural.append(classify(qs, answers))
        print(key, "generated", len(answers), flush=True)
    lengths = [list(map(len, v)) for v in work]
    keep = counts(lengths)
    for i, key in enumerate(files(n, teacher)):
        with server(key, cfg["files"][key], dest.with_suffix(f".read-{i}.log")) as (
            _,
            direct,
        ):
            empty = assemble(ids, [], keep, "empty")
            result = {"empty": classify(qs, complete(direct, empty))}
            for arm in LENGTHS:
                result[arm] = []
                for values in work:
                    prompts = assemble(ids, values, keep, arm)
                    result[arm].append(
                        classify(qs, complete(direct, prompts, arm == "matched"))
                    )
            readers.append(result)
        print(key, "scored", len(keep), flush=True)
    data = {
        "seconds": time.monotonic() - start,
        "readers": readers,
        "natural": natural,
        "lengths": lengths,
    }
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(doc, config(n, teacher))
    write(dest, doc)


def pair_scores(out):
    if len(out) % 2:
        raise ValueError("Unpaired answers")
    return [int(a == b == "right") for a, b in zip(out[::2], out[1::2], strict=True)]


def contributions(a, b, c, d):
    # Rows are readers. Columns are writers. The order is cut then response.
    writer = ((b - a) + (d - c)) / 2
    reader = ((c - a) + (d - b)) / 2
    interaction = d - b - c + a
    return [writer, reader, interaction]


def estimate(cells):
    items = [contributions(*values) for values in zip(*cells, strict=True)]
    if not items or len(items) % 2:
        raise ValueError("Uneven skill groups")
    half = len(items) // 2
    rng = random.Random(SEED)
    boot = [[], [], []]
    for _ in range(2000):
        sample = rng.choices(items[:half], k=half) + rng.choices(items[half:], k=half)
        for j, col in enumerate(zip(*sample, strict=True)):
            boot[j].append(sum(col))
    values = []
    for v, samples in zip(contributions(*map(sum, cells)), boot, strict=True):
        samples.sort()
        values.extend([f"{v:+.1f}", f"{samples[49]:+.1f} to {samples[1949]:+.1f}"])
    return values


def repeat_changes(old, new):
    def compare(pair):
        a, b = pair
        return [y - x for x, y in zip(a, b, strict=True)]

    first = compare(old)
    again = compare(new)
    if (
        not first
        or len(first) != len(again)
        or any(x not in (-1, 0, 1) for x in first + again)
    ):
        raise ValueError("Unmatched pair outcomes")
    return [
        first.count(1),
        first.count(-1),
        again.count(1),
        again.count(-1),
        sum(a == b == 1 for a, b in zip(first, again, strict=True)),
        sum(a == b == -1 for a, b in zip(first, again, strict=True)),
        sum(a * b < 0 for a, b in zip(first, again, strict=True)),
    ]


def report():
    stages, endpoints, impact, repeated = [], [], [], []
    for n, width in t.WIDTHS.items():
        for teacher in e.TEACHERS:
            if not marker(n, teacher).exists():
                continue
            cfg = config(n, teacher)
            result = verify(read(marker(n, teacher)), cfg)
            keep = counts(result["lengths"])
            start = 0
            for panel, count in PANELS.items():
                label = [width, teacher, panel]
                take = slice(start, start + count * 2)
                lens = keep[start // 2 : start // 2 + count]
                original_pairs, new_pairs = [], []
                for i, key in enumerate(files(n, teacher)):
                    old = cfg["original"][key][take]
                    new = result["natural"][i][take]
                    reader = result["readers"][i]
                    hits = [v == "right" for v in new]
                    original_pairs.append(
                        [int(a and b) for a, b in zip(old[::2], old[1::2], strict=True)]
                    )
                    new_pairs.append(pair_scores(new))
                    endpoints.append(
                        row(
                            *label,
                            NAMES[i],
                            count,
                            sum(
                                a and b
                                for a, b in zip(old[::2], old[1::2], strict=True)
                            ),
                            sum(pair_scores(new)),
                            sum(a != b for a, b in zip(old, hits, strict=True)),
                            sum(pair_scores(reader["empty"][take])),
                            sum(lens) // count,
                        )
                    )
                repeated.append(row(*label, *repeat_changes(original_pairs, new_pairs)))
                for arm in LENGTHS:
                    cells = [
                        pair_scores(out[take])
                        for reader in result["readers"]
                        for out in reader[arm]
                    ]
                    stages.append(row(*label, arm, count, *map(sum, cells)))
                    if arm != "partner":
                        impact.append(row(*label, arm, *estimate(cells)))
                start += count * 2
    if not stages:
        return []
    return [
        "### Did changing the writer or the reader drive the reversal?",
        "",
        "We [cross the two stages](ACTIVATIONS.md#did-changing-the-writer-or-the-reader-drive-the-reversal) on grid and revised evidence pairs. The 120B reference solved every selected pair. Original and rerun count complete pairs under autonomous decoding. Flips count individual answers that changed correctness when we regrouped the prompts. Empty closes the work field immediately. Tokens is the mean length of matched work, rounded down.",
        "",
        "| Width | Teacher | Panel | File | Pairs | Original | Rerun | Flips | Empty | Tokens |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *endpoints,
        "",
        "We compare the same pairs across the two autonomous runs with different batch neighbors. A gain means the response fit solved a pair the cut missed. Both counts refer to the very same gains or losses appearing twice. Opposite means that one run gained and the other lost that pair. This is a sensitivity check on repeated questions.",
        "",
        "| Width | Teacher | Panel | Gains | Losses | Rerun gains | Rerun losses | Both gains | Both losses | Opposite |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *repeated,
        "",
        "Each column gives the writer first and then the reader. Short caps the matched work at 96 tokens. Partner substitutes work from the other question at the same length. Mixed and partner results are diagnostic. Only the unassisted runs count toward deployment.",
        "",
        "| Width | Teacher | Panel | Work | Pairs | Cut, cut | Response, cut | Cut, response | Response, response |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
        *stages,
        "",
        "The contribution of changing each stage is averaged over both choices of the other stage. The two contributions sum to the net change in correct pairs. Interaction measures how much the gain from changing the writer depends on which reader we use. Descriptive intervals resample whole pairs within skill.",
        "",
        "| Width | Teacher | Panel | Work | Writer | 95% interval | Reader | 95% interval | Interaction | 95% interval |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *impact,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("n", type=int, choices=t.WIDTHS)
    cli.add_argument("teacher", choices=e.TEACHERS)
    args = cli.parse_args()
    run(args.n, args.teacher)
