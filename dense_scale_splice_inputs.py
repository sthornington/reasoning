"""Freeze two activation panels, with disjoint question groups and evidence subjects."""

import random
from functools import cache
from pathlib import Path

import dense_scale_factor_analysis as analysis
import dense_scale_factor_fresh as fresh
import dense_scale_splice_pack as d
from binding_portable import checksum
from width_study import read

s, j = d.s, d.j
z = s.z
e = s.f.steps.d
ROOT = d.ROOT / "replay"
READY = ROOT / "matched.json"
SCRIPT = Path(__file__)
SEED = 964131
SUBJECTS = [
    "Bell",
    "Flag",
    "Round",
    "Clock",
    "Chain",
    "Energy",
    "Pot",
    "Phone",
    "Mail",
    "Radio",
    "Bridge",
    "Key",
    "Mask",
    "Yard",
    "School",
    "Hand",
    "Body",
    "Major",
    "Card",
    "Text",
    "Head",
    "Life",
    "Program",
    "Signal",
]
FROZEN = fresh.study().student().marker(fresh.t.REF, fresh.t.DIRECT)


def config():
    return {
        "script": checksum(SCRIPT),
        "references": [
            read(k)["digest"]
            for k in (z.marker(z.FIT), z.marker(z.HELD), fresh.SEAL, FROZEN, e.READY)
        ],
        "source": [
            checksum(Path(m.__file__)) for m in (e, e.base.transfer, fresh, analysis, z)
        ],
    }


def new_pairs():
    rng = random.Random(SEED)
    questions = fresh.distinct()
    seq = fresh.study().student().inputs()[fresh.t.s.TEST]
    partner = s.f.pairs.partners(questions)
    for kind in fresh.t.KINDS:
        groups = sorted({q.group for q in questions if q.kind == kind})
        for group in rng.sample(groups, 6):
            i = rng.choice(
                [k for k, q in enumerate(questions) if q.group == group and not q.side]
            )
            pair = (i, partner[i])
            targets = []
            for k in pair:
                q = questions[k]
                index = z.s.CODES[q.code].index(q.answer)
                targets.append(z.c.trace.x.TARGETS[analysis.SYMBOLS[q.code][index]])
            yield [seq[k] for k in pair], targets
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        e.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    gen = j.d.previous.isolate(e)
    gen.SEED, gen.NAMES = SEED + 1, SUBJECTS
    if set(gen.NAMES) & set(e.NAMES):
        raise ValueError("Reused subject")
    data = []
    for row in gen.panel():
        x, y = gen.base.transfer.encode(tok, row)
        if y != [*e.WORDS[row["gold"]], tok.eos_token_id]:
            raise ValueError("Changed action template")
        data.append([x, y[0]])
    gen.validate(data)
    for i in range(24):
        start = 32 * i + 16 + 8 * ((i // 2) % 2) + i % 2
        a, b = data[start], data[start + 2]
        e.changed(a[0], b[0])
        yield [a[0], b[0]], [a[1], b[1]]


def validate(doc):
    rows = doc["entries"]
    if (
        len(rows) != 192
        or len({tuple(x) for x, _ in rows}) != 192
        or len(doc["targets"]) != 96
    ):
        raise ValueError("Duplicate or incomplete prompts")
    for i in range(0, len(rows), 2):
        (a, x), (b, y) = rows[i : i + 2]
        if x != y or x != z.locations(a, b) or len(a) > 512:
            raise ValueError("Invalid premise or evidence locations")
    for i in range(0, 96, 2):
        left, right = doc["targets"][i : i + 2]
        if left == right or {left, right} - set(z.c.trace.x.TARGETS):
            raise ValueError("Invalid pair targets")
        if i >= 48 and left != e.WORDS[e.FACT][0]:
            raise ValueError("Missing catalog request")
    return doc


def checked(file=READY):
    return validate(j.c.load(file, config()))


@cache
def frozen():
    return checked()


def run():
    if READY.exists():
        return checked()
    cfg = config()
    entries = [[x, ix] for x, ix in z.samples(z.HELD)]
    old = {tuple(seq) for seq, _ in z.samples(z.FIT)}
    targets = []
    for (a, b), labels in new_pairs():
        loc = z.locations(a, b)
        entries.extend([[a, loc], [b, loc]])
        targets.extend(labels)
    if any(tuple(seq) in old for seq, _ in entries):
        raise ValueError("Training overlap")
    ROOT.mkdir(exist_ok=True, parents=True)
    j.c.save(READY, cfg, {"entries": entries, "targets": targets}, checked)
    print("Frozen disjoint activation panels", len(entries), len(targets), flush=True)


def job():
    from campaign import Work

    return Work(
        "splice-inputs",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--splice-inputs"),
        (d.prior.READY, FROZEN, fresh.SEAL, e.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
