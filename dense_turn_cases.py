"""Train next moves before and after observing a result on the training exhibits."""

from pathlib import Path

import dense_request_fit as req
from binding_portable import checksum
from skills_probe import digest
from width_study import read

source = req.d.CALIB
ROOT = req.ac.ROOT / "turns"
READY = ROOT / "inputs.json"
transfer = source.cases.work.s.lessons.n.transfer
SAME = (0, 3, 4, 7)


def histories(rows):
    if (
        len(rows) != 8
        or [q["gold"] for q in rows[:7]] != ["FACT"] * 3 + ["WEB"] + ["FACT"] * 3
    ):
        raise ValueError("Changed training set")
    asked = rows[0]["user"].splitlines()[0]
    name = asked.split()[1].removesuffix(".")
    card = rows[3]["user"].splitlines()[1]
    irrelevant = rows[1]["user"].splitlines()[1]
    month = card.split()[4].removesuffix(".")
    info = rows[4]["user"].splitlines()[1]
    if not (
        card.startswith(f"{name} exhibit.")
        and not irrelevant.startswith(f"{name} exhibit.")
        and info.startswith(f"USGS {month}.")
    ):
        raise ValueError("Unmatched observation")
    first = [f"Action FACT {name}", card]
    second = [f"Action WEB {month}", info]

    def make(body, left, label):
        return {
            "system": rows[0]["system"],
            "user": "\n".join(
                [asked, *body, f"Lookups remaining: {left}. Next action?"]
            ),
            "gold": label,
        }

    return [
        *(rows[j] for j in SAME),
        make(first, 1, "WEB"),
        make(second, 1, "FACT"),
        make([irrelevant, *first], 1, "WEB"),
        make([*first, *second], 0, rows[7]["gold"]),
    ]


def examples():
    prior = source.examples()[: req.d.GUARD]
    return [q for i in range(0, req.d.GUARD, 8) for q in histories(prior[i : i + 8])]


def config():
    return {
        "code": checksum(Path(__file__)),
        "source": read(source.INPUTS)["digest"],
        "examples": digest(examples()),
        "encoding": checksum(Path(transfer.__file__)),
    }


def check(data, previous, prompts):
    if len(data) != 96 or len({tuple(seq) for seq, y in data}) != 96:
        raise ValueError("Incorrect sample count")
    for i, ((seq, label), q) in enumerate(zip(data, prompts, strict=True)):
        if (
            seq[:2] != [1, 17]
            or seq[-4:] != [34, 35, 6566, 1058]
            or not 8 < len(seq) <= 512
            or any(type(t) is not int or not 0 <= t < 131072 for t in seq)
            or label != source.cases.WORDS[q["gold"]][0]
        ):
            raise ValueError("Bad tokens")
        if i % 8 < 4 and data[i] != previous[i // 8 * 8 + SAME[i % 8]]:
            raise ValueError("Changed original history")
    return data


def checked(file=READY):
    return check(req.c.load(file, config()), source.inputs(), examples())


def prepare():
    if READY.is_file():
        return checked()
    from transformers import AutoTokenizer

    live = source.cases.trial.s.c.d.prior.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    data = []
    for q in examples():
        prefix, target = transfer.encode(tok, q)
        if target != [*source.cases.WORDS[q["gold"]], tok.eos_token_id]:
            raise ValueError("Changed labels")
        data.append([prefix, target[0]])
    ROOT.mkdir(exist_ok=True, parents=True)
    req.c.save(READY, config(), data, checked)
    print("Verified teacher-independent histories", len(data), flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
