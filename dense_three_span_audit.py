"""Retrospective diagnostics only. None of these benchmark tokens enter training."""

from pathlib import Path

import dense_three_span as data
from binding_portable import checksum
from skills_probe import digest
from width_study import read

old = data.tools
SCRIPT = Path(__file__)
READY = data.ROOT / "audit" / "request-lengths.json"


def requests():
    for lab, bench in old.old.s.PANELS:
        for i, q in enumerate(bench.panel()):
            if q["need"] in ("catalog", "both"):
                yield lab, i, q["name"]


def config():
    return {
        "driver": checksum(SCRIPT),
        "requests": digest(list(requests())),
        "tokenizer": checksum(data.c.s.tokenizer_path() / "tokenizer.json"),
        "control": read(old.stage().marker(data.e.RESET))["digest"],
    }


def checked(file=READY):
    doc = data.j.c.load(file, config())
    if len(doc) != 144 or any(
        len(y) not in (4, 5, 6)
        or y[:2] != data.c.s.WORDS["FACT"]
        or y[-1] != 2
        or 2 in y[:-1]
        for y in doc
    ):
        raise ValueError("Incorrect audit labels")
    return doc


def prepare():
    if READY.is_file():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        data.c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    doc = []
    for lab, i, name in requests():
        y = tok.encode(" FACT " + name, add_special_tokens=False)
        if tok.decode(y).strip() != "FACT " + name:
            raise ValueError("Noncanonical name")
        doc.append(y + [2])
    READY.parent.mkdir(exist_ok=True, parents=True)
    data.j.c.save(READY, config(), doc, checked)
    print("Verified argument targets", len(doc), flush=True)


def totals(items, labels):
    counts = [[0] * 6 for _ in range(3)]
    for a, y in zip(items, labels, strict=True):
        size = len(y) - 3
        if size not in (1, 2, 3) or not a:
            raise ValueError("Unexpected length")
        names = counts[size - 1]
        stats = (
            True,
            a[:2] == y[:2],
            a[:3] == y[:3],
            a == y,
            size > 1 and a[:3] == y[:3] and a[3:4] != y[3:4],
            size > 1 and a == y[:3] + [2],
        )
        for i, k in enumerate(stats):
            names[i] += int(k)
    return counts


def score(z, name):
    out = {}
    for lab, bench in old.old.s.PANELS:
        _, rows, _, _ = z.collect(z.batches(name, lab, 0), len(bench.panel()))
        out[lab] = rows
    selected = [list(out[lab][i][0]) for lab, i, _ in requests()]
    return totals(selected, checked())


def job():
    from campaign import Work

    return Work(
        "span-length-audit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--span-audit"),
        (old.stage().marker(data.e.RESET),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
