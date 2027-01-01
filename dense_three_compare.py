"""Independent changes to the threshold and observation, balanced by instruction."""

import random
import re
from functools import cache
from pathlib import Path

import dense_three_address_trial as base
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, s = base.f, base.pairs.s
j, cmd = f.j, f.tr.commands.p
ROOT = f.ROOT / "compare"
SCRIPT = Path(__file__)
READY = ROOT / "cases.json"
TRAIN = 192
N = TRAIN * 2
SEED = 870562


def examples():
    rng = random.Random(SEED)
    codes = rng.sample(range(100, 1000), 24 * 2 * 3)
    for q in s.panel():
        if q["step"] != "both":
            continue
        i = q["index"]
        form = int(q["contrast"])
        group = i * 2 + form
        pivot = 56 + group if i < 12 else 57 + ((group - 24) * 7) % 22
        gap = 1 if i < 12 else 2 + int((group - 24) % 4 in (0, 3))
        lines = q["user"].splitlines()
        records = []
        for k, line in enumerate(lines[1:4]):
            name, month, _ = base.pairs.PATTERN.fullmatch(line).groups()
            records.append(
                f"{name} exhibit. Sample month {month}. Catalog card {codes[3 * group + k]}."
            )
        order = (i + form) % 3
        records = records[2 - order :] + records[: 2 - order]
        for changed in ("reading", "threshold"):
            for sign in (-1, 1):
                reference = pivot if changed == "reading" else pivot - sign * gap
                value = pivot if changed == "threshold" else pivot + sign * gap
                opening = re.sub(r"\d\.\d\?$", f"{reference / 10:.1f}?", lines[0])
                observation = re.sub(
                    r"magnitude \d\.\d\.", f"magnitude {value / 10:.1f}.", lines[4]
                )
                text = "\n".join([opening, *records, observation, *lines[5:]])
                label = s.YES if q["above"] == (sign > 0) else s.NO
                sample = {**q, "user": text, "gold": label}
                target = cmd.command(sample)
                if target != f"{label} {codes[3 * group + 2]} {value / 10:.1f}":
                    raise ValueError("Contradictory comparison")
                yield sample, changed, reference, value, order, target


def decimals(seq):
    d = f.p.DIGIT
    return [
        k
        for k in range(len(seq) - 2)
        if d <= seq[k] < d + 10 and seq[k + 1] == 1046 and d <= seq[k + 2] < d + 10
    ]


def digits(n):
    return [f.p.DIGIT + int(c) for c in str(n)]


def validate(data):
    if len(data) != N or len({tuple(x) for x, _ in data}) != N:
        raise ValueError("Repeated counterfactual")
    for i, ((seq, y), (q, changed, ref, value, order, _)) in enumerate(
        zip(data, examples(), strict=True)
    ):
        a, b = decimals(seq)
        card = f.p.card_positions(seq)[order]
        if (
            len(seq) >= 488
            or q["index"] != i // 16
            or len(y) != 10
            or y
            != s.WORDS[q["gold"]]
            + [1032]
            + [seq[k] for k in card]
            + [1032]
            + seq[b : b + 3]
            + [2]
            or seq[a : a + 3] != digits(ref)[0:1] + [1046] + digits(ref)[1:]
            or seq[b : b + 3] != digits(value)[0:1] + [1046] + digits(value)[1:]
            or (value > ref) != (i % 2 == 1)
        ):
            raise ValueError("Changed evidence or answer")
        if i % 2:
            x, prev = data[i - 1]
            diff = {k for k, (u, v) in enumerate(zip(x, seq, strict=True)) if u != v}
            site = b if changed == "reading" else a
            if not diff or not diff <= {site, site + 2} or prev[0] == y[0]:
                raise ValueError("Change must reverse the answer")
    return data


@cache
def config():
    return {
        "script": checksum(SCRIPT),
        "source": read(cmd.READY)["digest"],
        "examples": digest(list(examples())),
        "tokenizer": checksum(s.tokenizer_path() / "tokenizer.json"),
    }


def checked(file=READY):
    return validate(j.c.load(file, config()))


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    data = []
    for q, *_, answer in examples():
        seq, y = s.base.transfer.encode(tok, {**q, "gold": answer})
        if tok.decode(y[:-1]).strip() != answer:
            raise ValueError("Wrong command")
        data.append([seq, y])
    validate(data)
    ROOT.mkdir(parents=True, exist_ok=True)
    j.c.save(READY, config(), data, checked)
    print("Verified paired comparisons", len(data), flush=True)


@cache
def train():
    seq = s.checked()
    old = cmd.checked()[: cmd.N_TRAIN]
    if len(old) != 96 or any(row["name"] >= 12 for row in old):
        raise ValueError("Held command in training")
    rows = [(seq[row["index"]][0], row["ids"], row["kind"]) for row in old]
    rows.extend(
        (x, y, q["gold"])
        for (x, y), (q, *_) in zip(
            checked()[:TRAIN], list(examples())[:TRAIN], strict=True
        )
    )
    if len(rows) != 288 or len({tuple(x) for x, _, _ in rows}) != len(rows):
        raise ValueError("Repeated training records")
    return rows


def job():
    from campaign import Work

    return Work(
        "compare-counterfactuals",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--compare-cases"),
        (cmd.READY, base.pairs.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
