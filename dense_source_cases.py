"""New exhibit names and matched evidence changes outside the two scored catalogs."""

import random
from collections import Counter
from pathlib import Path

import dense_fork_trial as trial
import work_preserve as work
from binding_portable import checksum
from skills_probe import digest
from width_study import read

pack, rank, c = trial.pack, trial.rank, trial.c
e = work.f.e
ROOT = rank.ROOT / "source"
INPUTS = ROOT / "inputs.json"
TOKENS = (19267, 1488, 57445, 14089)
WORDS = {"FACT": [19267, 4061], "WEB": [1488, 34112], "YES": [57445], "NO": [14089]}
NAMES = [
    "Red",
    "Blue",
    "Black",
    "Gray",
    "White",
    "Pink",
    "Gold",
    "Rock",
    "Stone",
    "Cloud",
    "Sea",
    "Star",
    "Sun",
    "Moon",
    "Sky",
    "Fire",
    "Water",
    "River",
    "Forest",
    "Rain",
    "Snow",
    "Light",
    "Wind",
    "North",
]
SEED = 1255109
HALF = 96


def topics():
    names = NAMES.copy()
    random.Random(SEED).shuffle(names)
    return names


def examples():
    g = trial.v.t.search.c.g
    excluded = {q["name"] for mod in (g.t.task, g) for q in mod.panel()}
    names = topics()
    if len(set(names)) != 24 or set(names) & (excluded | set(e.task.TOPICS)):
        raise ValueError("Topics overlap")
    snapshot = read(e.SNAPSHOT)
    rows = []
    for split in (0, 1):
        roster = names[12 * split : 12 * (split + 1)]
        months = list(e.task.MONTHS.values())
        random.Random(SEED + 1 + split).shuffle(months)
        for j, (name, month) in enumerate(zip(roster, months, strict=True)):
            yes = j % 2 == 0
            threshold = 7.0
            above = (snapshot[month]["magnitude"] >= threshold) == yes
            relation = "at least" if above else "less than"
            q = f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {relation} {threshold:.1f}?"
            observation = e.source_text(snapshot, "web", month)
            # Only the card's name varies across the two distractors and the hit.
            for supplied in (False, True):
                for offset in (None, 1, 5, 0):
                    lines = [q]
                    if offset is not None:
                        topic = roster[(j + offset) % 12]
                        lines.append(
                            f"{topic} exhibit. Sample month {month}. Catalog card {401 + j * 7 + split * 101}."
                        )
                    if supplied:
                        lines.append(observation)
                    lines.append("Lookups remaining: 2. Next action?")
                    gold = "FACT"
                    if offset == 0:
                        gold = ("YES" if yes else "NO") if supplied else "WEB"
                    rows.append(
                        {"system": e.SYSTEM, "user": "\n".join(lines), "gold": gold}
                    )
    if len({row["user"] for row in rows}) != 2 * HALF:
        raise ValueError("Duplicate case")
    return rows


def config():
    return {
        "seed": SEED,
        "driver": checksum(Path(__file__)),
        "cases": digest(examples()),
        "template": checksum(Path(work.s.lessons.n.transfer.__file__)),
        "commands": list(TOKENS),
        "calibration": digest(trial.s.c.d.inputs()[384:392]),
    }


def validate(data):
    if len(data) != 2 * HALF or len({tuple(x) for x, _ in data}) != 2 * HALF:
        raise ValueError("Missing matched prompt")
    for p, label in data:
        if (
            not 8 < len(p) <= 512
            or p[:2] != [1, 17]
            or p[-4:] != [34, 35, 6566, 1058]
            or not all(type(k) is int and 0 <= k < 131072 for k in p)
            or label not in TOKENS
        ):
            raise ValueError("Invalid action input")
    for start in (0, HALF):
        if Counter(y for _, y in data[start : start + HALF]) != dict(
            zip(TOKENS, [72, 12, 6, 6], strict=True)
        ):
            raise ValueError("Unbalanced choices")
    for i in range(0, 2 * HALF, 8):
        labels = [x[1] for x in data[i : i + 8]]
        if labels != [TOKENS[0]] * 3 + [TOKENS[1]] + [TOKENS[0]] * 3 + [
            TOKENS[2 + (i // 8) % 2]
        ]:
            raise ValueError("Changed action")
        anchors = []
        for j in (i, i + 4):
            prompts = [x[0] for x in data[j + 1 : j + 4]]
            changes = [
                (k, v)
                for k, v in enumerate(zip(*prompts, strict=True))
                if len(set(v)) > 1
            ]
            if len(changes) != 1 or len(set(changes[0][1])) != 3:
                raise ValueError("Card change is not a single token")
            anchors.append(changes[0])
        if anchors[0] != anchors[1]:
            raise ValueError("Different substitution")


def checked(path=INPUTS):
    data = c.load(path, config())
    validate(data)
    return data


def prepare():
    if INPUTS.exists():
        return checked()
    from transformers import AutoTokenizer

    live = trial.s.c.d.prior.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    encode = work.s.lessons.n.transfer.encode
    earlier = [encode(tok, x)[0] for x in trial.s.c.d.examples()[0][1][:8]]
    if earlier != trial.s.c.d.inputs()[384:392]:
        raise ValueError("Changed chat template")
    data = []
    for x in examples():
        prefix, action = encode(tok, x)
        if action != [*WORDS[x["gold"]], tok.eos_token_id]:
            raise ValueError("Changed action encoding")
        data.append([prefix, action[0]])
    validate(data)
    ROOT.mkdir(exist_ok=True, parents=True)
    c.save(INPUTS, config(), data, checked)
    print("Verified single-token substitutions on", len(data), "histories", flush=True)


if __name__ == "__main__":
    prepare()
