"""Cross the measured quantity and negative wording on the same 24 new records."""

import random

import rule_vote_readout as r
from inquiry import write
from skills_probe import digest
from width_study import read

g, v = r.g, r.v
ROOT = r.edit.ROOT / "cross"
IDS = ROOT / "requests.json"
SEED = 316957
N = 24
SUBJECTS = ("maximum wave height", "largest earthquake magnitude")
QUESTIONS = ("at least", "below", "less than")
PIN = "4c134bdb775f18a11cf09e6179cae35a2ee2754df728d032e586aaa53a6066dd"


def records():
    rng = random.Random(SEED)
    names = rng.sample(
        [
            a + b
            for a in (
                "Ark",
                "Bem",
                "Gen",
                "Dor",
                "Niv",
                "Sul",
                "Pra",
                "Ver",
                "Wan",
                "Tor",
            )
            for b in ("well", "way", "side", "view", "park", "hill", "ford", "vale")
        ],
        2 * N,
    )
    codes = rng.sample(range(101, 999), 2 * N)
    dates = rng.sample(
        [f"{y}-{m:02}" for y in range(2040, 2046) for m in range(1, 13)], 2 * N
    )
    result = []
    for i in range(N):

        def card(j):
            return f"Station {names[j]}. Card {codes[j]}. Sampling month {dates[j]}."

        k = 2 * i
        first = f"Action FACT {names[k]}\n" if i % 2 == 0 else ""
        prefix = f"{card(k + 1)}\n{first}{card(k)}\nAction WEB {dates[k]}\nArchive {dates[k]}. "
        cut = 10 * rng.randrange(4, 9) + (0 if i % 3 == 0 else rng.randrange(1, 9))
        result.append((names[k], cut, prefix, i % 2))
    return result


def prompts():
    for index, (name, cut, prefix, left) in enumerate(records()):
        for subject in SUBJECTS:
            system = g.SYSTEM.replace(
                "maximum wave height for that month in meters",
                subject + " for that month",
            ).replace("measured height", "measured value")
            for j in (-1, 0, 1):
                values = f"{prefix}{subject.capitalize()} {(cut + j) / 10:.1f}.\nLookups remaining: {left}. Next action?"
                for op in QUESTIONS:
                    q = f"Use the month assigned to station {name}. Was the {subject} that month {op} {cut / 10:.1f}?"
                    yield (
                        index,
                        subject,
                        j,
                        op,
                        {
                            "system": system,
                            "user": q + "\n" + values,
                            "gold": "YES" if (j >= 0) == (op == QUESTIONS[0]) else "NO",
                        },
                    )


def validate(data):
    if len(data) != 18 * N or len({p["user"] for *_, p in data}) != len(data):
        raise ValueError("Incomplete set")
    for i, (idx, subject, j, op, p) in enumerate(data):
        if (idx, subject, j, op) != (
            i // 18,
            SUBJECTS[i // 9 % 2],
            i // 3 % 3 - 1,
            QUESTIONS[i % 3],
        ):
            raise ValueError("Wrong order")
        ref = data[i - i % 3][-1]
        if (
            p["system"] != ref["system"]
            or p["user"].replace(op + " ", QUESTIONS[0] + " ") != ref["user"]
            or p["gold"] != ("YES" if i % 9 in (1, 2, 3, 6) else "NO")
        ):
            raise ValueError("Changed wording, history or gold")
        if subject == SUBJECTS[1]:
            old = data[i - 9][-1]
            for key in ("system", "user", "gold"):
                text = (
                    p[key]
                    .replace(subject, SUBJECTS[0])
                    .replace(subject.capitalize(), SUBJECTS[0].capitalize())
                )
                if text != old[key]:
                    raise ValueError("Subjects do not match")


def prepare():
    from transformers import AutoTokenizer

    live = v.p.q.ex.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    data = list(prompts())
    validate(data)
    rows = []
    for i, subject, j, op, p in data:
        ids, target = v.lessons.m.nt.transfer.encode(tok, p)
        rows.append([i, subject, ids, target[0]])
    print("Crossover", len(rows), digest(rows))
    if PIN and digest(rows) != PIN:
        raise ValueError("Changed tokenizer")
    ROOT.mkdir(exist_ok=True, parents=True)
    write(IDS, {"source": digest(data), "rows": rows})


def inputs():
    data = list(prompts())
    validate(data)
    doc = read(IDS)
    rows = doc["rows"]
    if digest(data) != doc["source"] or digest(rows) != PIN:
        raise ValueError("Changed cross")
    previous = {tuple(x) for _, _, x, _ in [*g.inputs(), *v.inputs(), *r.s.inputs()]}
    for (idx, subject, _, _, p), (a, b, ids, y) in zip(data, rows, strict=True):
        if (
            idx != a
            or subject != b
            or ids[-4:] != [34, 35, 6566, 1058]
            or not 4 < len(ids) <= 512
            or tuple(ids) in previous
            or y != r.s.VOTE[p["gold"]]
            or any(ids.count(k) != 1 for k in r.edit.TOKENS)
        ):
            raise ValueError("Repeated or invalid request")
        previous.add(tuple(ids))
    return rows


if __name__ == "__main__":
    prepare()
