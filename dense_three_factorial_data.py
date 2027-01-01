"""Hold evidence fixed across a change in the measurement and question order."""

from functools import cache
from pathlib import Path

import dense_three_phase_fit as fit
import dense_three_request_data as prior
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "factorial"
READY = ROOT / "sealed.json"
SEED = 307643
SUBJECTS = 12
PER = 20
COUNT = SUBJECTS * PER
CONDITIONS = ("Quake first", "Quake last", "Light first", "Light last")
N = COUNT * len(CONDITIONS)
d, t = prior.d, prior.t


@cache
def exclude():
    return prior.excluded() | {s for g in prior.checked()["names"] for s in g}


def subjects(tok):
    z = isolated(prior)
    z.SEED, z.TRAIN, z.TEST = SEED, 0, SUBJECTS
    return [v[i % 3] for i, v in enumerate(z.names(tok, exclude()))]


def present(q, name, light, last):
    if q["domain"] or q["index"] < d.TRAIN:
        raise ValueError("Expected reserved source")
    question, body = q["user"].split("\n", 1)
    op = "at least" if q["above"] else "less than"
    limit = question.rsplit(op + " ", 1)[-1]
    if (
        name not in question
        or len(limit) != 4
        or not limit.endswith("?")
        or limit[1] != "."
        or not (limit[0] + limit[2]).isdigit()
    ):
        raise ValueError("Missing name or threshold")
    subject = f"the sample month of exhibit {name}"
    measurement = "the largest global earthquake magnitude"
    test = f"{measurement} {op} {limit[:-1]}"
    line = f"Was {test} in {subject}?" if last else f"For {subject}, was {test}?"
    system = q["system"]
    if light:

        def change(s):
            return (
                s.replace("exhibit", "sensor")
                .replace("USGS", "Observatory")
                .replace("largest global earthquake magnitude", "peak light intensity")
                .replace("Maximum magnitude", "Peak intensity")
                .replace("measured magnitude", "measured intensity")
            )

        system, line, body = map(change, (system, line, body))
    return dict(
        q, system=system, user=line + "\n" + body, domain=int(light), last=bool(last)
    )


def questions(names):
    if len(names) != SUBJECTS or len(set(names)) != SUBJECTS or set(names) & exclude():
        raise ValueError("Overlapping subject")
    z = isolated(d)
    z.SEED = SEED
    source = list(z.examples(d.checked()["names"][: d.TRAIN] + names))[
        d.N : d.N + d.EXAM
    ]
    base = [q for q in source if q["above"] == bool(q["index"] % 2)]
    if len(base) != COUNT:
        raise ValueError("Incomplete comparison")
    return [
        present(q, names[q["index"] - d.TRAIN], light, last)
        for light in (False, True)
        for last in (False, True)
        for q in base
    ]


def config():
    return {
        "driver": checksum(SCRIPT),
        "seed": SEED,
        "sealed_after": read(fit.READY)["digest"],
        "prior": read(prior.READY)["digest"],
        "source": read(d.READY)["digest"],
        "excluded": digest(sorted(exclude())),
        "tokenizer": checksum(d.c.s.tokenizer_path() / "tokenizer.json"),
        "encoder": checksum(Path(d.c.s.base.transfer.__file__)),
    }


def validate(doc, qs):
    rows = doc["rows"]
    if (
        len(rows) != N
        or len(qs) != N
        or digest(qs) != doc["questions"]
        or len({tuple(seq) for seq, _ in rows}) != N
    ):
        raise ValueError("Changed prompts")
    for i, ((seq, y), q) in enumerate(zip(rows, qs, strict=True)):
        j, k = divmod(i, COUNT)
        original = qs[k]
        tag = q["gold"].split()[0]
        size = {"FACT": 4 + (k // PER) % 3, "WEB": 11, "YES": 10, "NO": 10}[tag]
        first = d.c.s.WORDS[tag]
        if (
            q["index"] != d.TRAIN + k // PER
            or q["state"] != k % 10
            or q["last"] != bool(j % 2)
            or q["domain"] != j // 2
            or q["gold"] != original["gold"]
            or y != rows[k][1]
            or seq[:2] != [1, 17]
            or len(seq) + len(y) >= 488
            or y[: len(first)] != first
            or len(y) != size
            or y[-1] != 2
            or 2 in y[:-1]
            or any(type(v) != int or not 0 <= v < 131072 for v in seq + y)
        ):
            raise ValueError("Mismatched crossing")
        if j % 2:
            before = qs[i - COUNT]
            if (
                q["system"] != before["system"]
                or q["user"].split("\n", 1)[1] != before["user"].split("\n", 1)[1]
            ):
                raise ValueError("Evidence changed with question order")
    for i in range(0, COUNT, PER):
        for k in range(i, i + 10):
            a, b = (qs[v]["gold"].split()[0] for v in (k, k + 10))
            if (a, b) not in {
                ("FACT", "FACT"),
                ("WEB", "WEB"),
                ("YES", "NO"),
                ("NO", "YES"),
            }:
                raise ValueError("Unexpected response to threshold")
    return doc


@cache
def checked(file=READY):
    doc = t.j.c.load(file, config())
    return validate(doc, questions(doc["names"]))


def prepare():
    if READY.is_file():
        return checked()
    from transformers import AutoTokenizer

    fit.checked()
    tok = AutoTokenizer.from_pretrained(
        d.c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    names = subjects(tok)
    qs = questions(names)
    rows = []
    old = set(map(tuple, fit.tr.inputs()))
    old.update(tuple(seq) for seq, _ in d.checked()["data"])
    for split in ("train", "test"):
        old.update(tuple(seq) for seq, _, _ in prior.checked()[split])
    for q in qs:
        seq, y = d.c.s.base.transfer.encode(tok, q)
        if (
            tok.decode(y[:-1]).strip() != q["gold"]
            or tuple(seq) in old
            or d.c.s.base.transfer.encode(tok, {**q, "gold": "unused"})[0] != seq
        ):
            raise ValueError("Repeated case or label exposure")
        rows.append([seq, y])
    doc = {"names": names, "questions": digest(qs), "rows": rows}
    validate(doc, qs)
    ROOT.mkdir(exist_ok=True, parents=True)
    t.j.c.save(READY, config(), doc, checked)
    print(
        "Sealed matched threshold pairs and four presentations", len(rows), flush=True
    )


def job():
    from campaign import Work

    return Work(
        "phase-factorial-inputs",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--phase-factorial-inputs",
        ),
        (fit.READY, prior.READY, d.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
