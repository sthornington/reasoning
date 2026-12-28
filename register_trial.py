"""Independent complete-answer follow-up to the evidence restoration map."""

import argparse
import asyncio
import random
from itertools import permutations

import layer_trial as t
from inquiry import write
from skills_probe import digest
from width_study import read

m = t.a.m
SEED = 891627
TRAINS = "Trains"
SPLITS = (*m.SPLITS, TRAINS)
FILES = {
    "teacher": "120B teacher",
    **{k: label for k, label in t.FILES.items() if k != t.a.CONTROL},
}


def trains():
    rng = random.Random(SEED)
    names = rng.sample(range(1000, 9800), 96)
    orders = list(permutations(range(3))) * 4
    rng.shuffle(orders)
    cities = (
        "Leeds",
        "York",
        "Durham",
        "Liverpool",
        "Bath",
        "Bristol",
        "London",
        "Cardiff",
    )
    rows = []
    for i, order in enumerate(orders):
        target, other, third, spare = names[4 * i : 4 * i + 4]
        cities_used = rng.sample(cities, 3)
        for side in (0, 1):
            question = f"Does train {target} terminate at {cities_used[side]}?"
            for j, ids in enumerate(
                ((target, other, third), (spare, other, third), (target, spare, third))
            ):
                board = [f"Train {ids[n]} ends at {cities_used[n]}." for n in order]
                rows.append(
                    (
                        "Consult only the departure board. Answer YES or NO. When the train is unlisted, answer UNKNOWN. Write one word.",
                        "\n".join([*board, question]),
                        2 if j == 1 else side,
                    )
                )
    if len({row[1] for row in rows}) != 144:
        raise ValueError("Duplicate departure")
    return rows


def panels():
    return {**{s: m.panel(s)[:-3] for s in m.SPLITS}, TRAINS: trains()}


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown file")
    return t.a.ROOT / k / "register.json"


def config(k):
    cfg = {
        "version": 1,
        "questions": digest(panels()),
        "mode": t.MODE,
        "limit": t.quick.BUDGET,
    }
    if k == "teacher":
        return {**cfg, "model": t.e.rev.fingerprint(k)}
    return {
        **cfg,
        "model": t.file_info(k)[1]["sha256"],
        "runtime": t.runtime.checked(),
        "batch": t.e.pr.BATCH,
        "context": t.e.pr.CONTEXT,
    }


async def evaluate(engine, mode):
    data = {}
    if mode != t.MODE:
        raise ValueError("Incorrect mode")
    for key, rows in panels().items():
        res = engine.generate([(s, q) for s, q, _ in rows], t.quick.BUDGET)
        data[key] = []
        for (_, q, _), (text, n, done) in zip(rows, res, strict=True):
            label = text.strip().upper()
            pred = (m.LABELS.index(label) if label in m.LABELS else -1) if done else -2
            data[key].append([digest(q), pred, n])
    return {"answers": data}


def score(data):
    if set(data) != set(SPLITS):
        raise ValueError("Different panels")
    scores = {}
    for split, qs in panels().items():
        hits = set()
        missing = extra = invalid = cut = 0
        for i, ((_, q, gold), (uid, pred, n)) in enumerate(
            zip(qs, data[split], strict=True)
        ):
            if (
                uid != digest(q)
                or pred not in (-2, -1, 0, 1, 2)
                or not 0 <= n <= t.quick.BUDGET
            ):
                raise ValueError("Bad register response")
            if pred == gold:
                hits.add(i)
                missing += int(gold == 2)
            invalid += int(pred == -1)
            cut += int(pred == -2)
            extra += int(gold != 2 and pred == 2)
        complete = sum(set(range(i, i + 6)) <= hits for i in range(0, len(qs), 6))
        scores[split] = {
            "known": len(hits) - missing,
            "absent": missing,
            "extra": extra,
            "complete": complete,
            "invalid": invalid,
            "limit": cut,
            "wins": hits,
        }
    return scores


def checked(k):
    doc = read(marker(k))
    if doc["config"] != config(k) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed register trial")
    return score(doc["data"]["answers"])


def save(k, cfg, data):
    expected = score(data["answers"])
    if cfg != config(k):
        raise ValueError("Changed experiment")
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    if checked(k) != expected:
        raise ValueError("Register replay mismatch")
    print(
        k,
        [(n, s["known"], s["absent"], s["complete"]) for n, s in expected.items()],
        flush=True,
    )


async def teacher(engine):
    if not marker("teacher").exists():
        save("teacher", config("teacher"), await evaluate(engine, t.MODE))
    checked("teacher")


def jobs():
    from campaign import Work

    for k in FILES:
        if k == "teacher":
            continue
        yield Work(
            "register-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "register_trial.py",
                k,
            ),
            (t.marker(k), m.DONE),
        )


def report():
    from followups import row

    stats = {k: checked(k) for k in FILES if marker(k).exists()}
    if not stats:
        return []
    out = [
        "## Do the exported files recognize missing evidence?",
        "",
        "The [complete-answer test](ACTIVATIONS.md#do-restored-layers-support-complete-replies-on-new-registers) uses a 24-token limit. Parcels determined the layer ranking and assignments tested the ranking. Trains adds a third entry and changes the question. Known and Absent count correct answers with and without evidence. Extra counts inappropriate abstentions. Each group requires six exact answers. Lost counts correct teacher answers the file missed. A dash means pending.",
        "",
    ]
    for split in SPLITS:
        n = 24 if split == TRAINS else 12
        out.extend(
            [
                f"### {split}",
                "",
                f"| File | Known /{4 * n} | Absent /{2 * n} | Extra | Groups /{n} | Invalid | Limit | Lost |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k, v in stats.items():
            s = v[split]
            lost = (
                len(stats["teacher"][split]["wins"] - s["wins"])
                if "teacher" in stats
                else "–"
            )
            out.append(
                row(
                    FILES[k],
                    *(
                        s[j]
                        for j in (
                            "known",
                            "absent",
                            "extra",
                            "complete",
                            "invalid",
                            "limit",
                        )
                    ),
                    lost,
                )
            )
        out.append("")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=tuple(k for k in FILES if k != "teacher"))
    k = parser.parse_args().key
    cfg = config(k)
    result = asyncio.run(
        t.deploy(k, t.MODE, cfg, marker(k).with_suffix(".log"), evaluate)
    )
    save(k, cfg, result)
