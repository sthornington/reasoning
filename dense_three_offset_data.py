"""Independent paired calibration and replication with disjoint entity labels."""

import re
from functools import cache
from pathlib import Path

import dense_three_logic_trial as logic
import dense_three_span as span
from binding_portable import checksum
from skills_probe import digest
from width_study import read

panel, t = logic.panel, logic.t
SCRIPT = Path(__file__)
ROOT = logic.ROOT / "offset"
READY = ROOT / "panel.json"
TRAIN, REPEAT = "calibration", "repeat"
SEEDS = {TRAIN: 6951047, REPEAT: 18134503}
PREFIX = {TRAIN: "BCDHKV", REPEAT: "EFGJRT"}
BASE = "LPNQSX"
ENTITY = re.compile(r"\b([A-Z])([0-9]{2})\b")


def wording(kind, text):
    edits = {
        "parcel": ("The mass of package ", "The weight of parcel "),
        "inventory": ("were taken out.", "were removed."),
        "order": ("reached the finish before", "crossed the line ahead of"),
        "route": (
            "The entire list of directed train services is",
            "The only one-way train connections are",
        ),
    }
    a, b = edits[kind]
    if a not in text:
        raise ValueError("Unexpected question text")
    if kind == "parcel":
        text = (
            text.replace("Package ", "Parcel ")
            .replace("has a mass of", "has a weight of")
            .replace("Is the mass of", "Is the weight of")
        )
    if kind == "inventory":
        text = text.replace("Bin ", "Container ").replace(
            "Does bin ", "Does container "
        )
    return text.replace(a, b)


@cache
def questions(split):
    raw = panel.generate(SEEDS[split])[panel.s.TEST]
    replace = dict(zip(BASE, PREFIX[split], strict=True))

    def rename(m):
        return replace[m[1]] + m[2]

    out = []
    for q in raw:
        text = ENTITY.sub(rename, q.prompt)
        if text == q.prompt or not {m[1] for m in ENTITY.finditer(text)} <= set(
            PREFIX[split]
        ):
            raise ValueError("Missing or overlapping entities")
        if split == REPEAT and q.group.split("-")[1] == "words":
            text = wording(q.kind, text)
        out.append(q._replace(prompt=text))
    if len({q.prompt for q in out}) != panel.N:
        raise ValueError("Repeated item")
    logic.profile.indices(out)
    return out


def config():
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(panel.SCRIPT),
        "prior": read(panel.SEAL)["digest"],
        "seeds": SEEDS,
        "prefixes": PREFIX,
        "tokenizer": checksum(span.c.s.tokenizer_path() / "tokenizer.json"),
        "questions": {k: digest(questions(k)) for k in SEEDS},
    }


def checked(file=READY):
    doc = t.j.c.load(file, config())
    if set(doc) != set(SEEDS):
        raise ValueError("Missing partition")
    earlier = logic.inputs()
    used = set(map(tuple, earlier))
    for k in SEEDS:
        ids = doc[k]
        new = set(map(tuple, ids))
        if (
            len(ids) != panel.N
            or len(new) != panel.N
            or used & new
            or any(
                q[:2] != [1, 17]
                or not 4 < len(q) < 488
                or min(q) < 0
                or max(q) >= 131072
                for q in ids
            )
        ):
            raise ValueError("Invalid or overlapping inputs")
        used.update(new)
    return doc


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(
        span.c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )

    def encode(q):
        return span.c.s.base.transfer.encode(
            tok, {"system": panel.s.SYSTEM, "user": q.prompt, "gold": q.answer}
        )[0]

    original = panel.stage().questions()
    if [encode(q) for q in original] != logic.inputs():
        raise ValueError("Tokenizer disagrees with generation controls")
    data = {k: [encode(q) for q in questions(k)] for k in SEEDS}
    t.j.c.save(READY, config(), data, checked)
    print("Verified independent calibration and repeat panels", panel.N, flush=True)


def job():
    from campaign import Work

    return Work(
        "reason-offset-inputs",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--reason-offset-inputs",
        ),
        (panel.SEAL, logic.marker(logic.BASE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
