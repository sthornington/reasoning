"""Hold evidence and decisions fixed while varying cue words, order and card count."""

import random
from collections import Counter

import verb_factor as f
from inquiry import write
from skills_probe import digest
from width_study import read

t, s = f.t, f.s
g, e = t.g, t.e
ROOT = f.ROOT / "format"
YEARS = {"season": "New year", "prior": "Earlier year"}
LAYOUTS = {"base": "Two cards", "third": "Extra card", "reverse": "Swapped"}
FORMS = {"lesson": "Lesson", "first": "Familiar", "second": "Reworded"}
STATES = ("measurement", "wrong", "mismatch", "reading")
ARMS = {k: f.MODES[k].split(",")[0] for k in ("0", "3", "4", "1")}


def marker(year, layout):
    if year not in YEARS or layout not in LAYOUTS:
        raise ValueError("Unknown opening experiment")
    return ROOT / f"{year}-{layout}.json"


def job(year, layout):
    from campaign import Work

    return Work(
        f"verb-format-{year}-{layout}",
        marker(year, layout),
        (
            "flock",
            ".local/gpu.lock",
            ".local/research-tools/bin/python",
            "-u",
            "memory_watch.py",
            "verb_format.py",
            year,
            layout,
        ),
        (t.READY, g.h.x.h.SNAPSHOT, s.marker(24)),
    )


def sources(year):
    if year == "season":
        b = t.b.load()
        t.seal()
        return b, b.catalog, t.panel(b, "first")
    if year != "prior":
        raise ValueError("Unknown panel")
    cat = read(g.h.x.h.SNAPSHOT)
    g.inputs(cat)
    return g.book, cat, g.panel()


def edit(q, book, form, layout):
    cards = list(q["others"])
    i = book.TOPICS.index(q["name"])
    extra = book.TOPICS[(i - i % 2 + 4) % 12]
    if extra in cards or extra == q["name"] or book.MONTHS[extra] == q["observation"]:
        raise ValueError("Extra card is relevant")
    if layout == "third":
        cards.append(extra)
    elif layout == "reverse":
        cards.reverse()
    elif layout != "base":
        raise ValueError("Unknown layout")
    text = q["q"]
    if form == "lesson":
        op = "at least" if q["above"] else "less than"
        text = f"Exhibit {q['name']}. Is the largest global earthquake magnitude in its sample month {op} {q['threshold']:.1f}?"
    elif form == "second":
        op = "at least" if q["above"] else "below"
        text = f"For {q['name']}, use the month on its card. Was the global maximum earthquake magnitude {op} {q['threshold']} during that month?"
    elif form != "first":
        raise ValueError("Unknown template")
    return {**q, "others": cards, "q": text}


def items(year, layout):
    book, cat, cases = sources(year)
    out = []
    for q in cases:
        if q["condition"] not in STATES:
            continue
        for form in FORMS:
            changed = edit(q, book, form, layout)
            required = e.NEEDS[q["need"]]
            if (
                ("facts" in required) == (q["name"] in changed["others"])
                or ("web" in required) == (q["month"] == changed["observation"])
                or len(set(changed["others"])) != (3 if layout == "third" else 2)
            ):
                raise ValueError("Incorrect evidence state")
            key = (book.TOPICS.index(q["name"]), q["above"], q["condition"], form)
            out.append((key, q, g.h.x.render(changed, [], cat, book)))
    random.Random(482920).shuffle(out)
    if (
        len({v[0] for v in out}) != 288
        or len({v[2] for v in out}) != 288
        or Counter((a[2], a[3]) for a, _, _ in out)
        != {(k, w): 24 for k in STATES for w in FORMS}
    ):
        raise ValueError("Incomplete crossing")
    return out


def config(year, layout):
    marker(year, layout)
    return {
        "panel": f.config(24, year),
        "layout": layout,
        "arms": list(ARMS),
        "version": 1,
        "prompts": digest(items(year, layout)),
    }


def generate(server, prompts):
    trials = {}
    before = None
    for arm in (*ARMS, "0"):
        server.metrics.clear()
        records = []
        for i in range(0, len(prompts), 12):
            replies, _ = server.complete(prompts[i : i + 12], arm)
            records.extend(replies)
        if len(records) != 288 or len(server.metrics) != 288:
            raise ValueError("Missing opening")
        metrics = server.metrics.copy()
        if arm == "0":
            if before is not None:
                if before != (records, metrics):
                    raise ValueError("Token rollback failed")
                continue
            before = records, metrics
        trials[arm] = {"scores": metrics, "records": records}
    return trials


def score(rows, results, book, cat):
    out = {}
    if set(results) != set(ARMS):
        raise ValueError("Missing physical conditions")
    for k, values in results.items():
        out[k] = {}
        for (key, q, _), logits, (ids, reply) in zip(
            rows, values["scores"], values["records"], strict=True
        ):
            text, n, done = reply
            if (
                not ids
                or len(ids) != n
                or not 1 <= n <= 24
                or (ids[-1] == 2) != done
                or (not done and n != 24)
                or f.winner(logits) != ids[0]
            ):
                raise ValueError("Unmatched reply")
            kind, arg = e.parse(text, done, book)
            required = e.NEEDS[q["need"]]
            if required:
                want = required[0]
                token = s.r.SELECT[int(want == "web")]
                correct = (kind, arg) == (want, e.keys(q)[want])
                start = ids[0] == token
            else:
                start = ids[0] not in s.r.SELECT
                correct = (
                    kind == "answer"
                    and e.score(q, [[kind, arg, n]], cat, 24, book)["minimal"]
                )
            out[k][key] = (start, correct, logits[0] - logits[1], kind)
    for left, right in (("0", "4"), ("3", "1")):
        if any(
            a[2:] != b[2:]
            for a, b in zip(
                results[left]["scores"], results[right]["scores"], strict=True
            )
        ):
            raise ValueError("Non-target answer changed")
    return out


def validate(year, layout, data):
    if (
        not 10080 <= data["state"] < 10600
        or not 0 < sum(data["buffers"].values()) < 1e6
    ):
        raise ValueError("Invalid runtime")
    book, cat, _ = sources(year)
    return score(items(year, layout), data["trials"], book, cat)


def checked(year, layout):
    d = read(marker(year, layout))
    if config(year, layout) != d["config"] or digest(d["data"]) != d["digest"]:
        raise ValueError("Changed conditions")
    return validate(year, layout, d["data"])


def run(year, layout):
    cfg = config(year, layout)
    file = marker(year, layout)
    file.parent.mkdir(parents=True, exist_ok=True)
    prompts = [prompt for _, _, prompt in items(year, layout)]
    data = s.run_worker(
        cfg["panel"]["model"],
        file,
        f.build(),
        f.Probe,
        lambda server: generate(server, prompts),
    )
    # Canonicalize token sequences and responses for private replay.
    import json

    data = json.loads(json.dumps(data))
    result = validate(year, layout, data)
    if config(year, layout) != cfg:
        raise ValueError("Inputs changed")
    write(file, {"config": cfg, "data": data, "digest": digest(data)})
    if checked(year, layout) != result:
        raise ValueError("Replay failed")
    for arm, cases in result.items():
        print(
            year,
            layout,
            arm,
            [
                [
                    sum(v[1] for key, v in cases.items() if key[2:] == (state, form))
                    for state in STATES
                ]
                for form in FORMS
            ],
        )


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
