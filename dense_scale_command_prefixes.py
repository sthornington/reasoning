"""Balanced synthetic tool commands, before any autonomous held evaluation."""

import re
from collections import Counter
from pathlib import Path

import dense_evidence_states as s
import dense_scale_bridge_capture as x
from binding_portable import checksum
from skills_probe import digest

ROOT = x.ROOT / "commands"
SCRIPT = Path(__file__)
READY = ROOT / "prefixes.json"
N_TRAIN = 96
N_EVAL = 48
EOS = 2
TAGS = (s.FACT, s.WEB, s.YES, s.NO)


def chosen():
    for i, row in enumerate(s.panel()):
        name = row["index"]
        if name >= 12 and row["contrast"] != bool(name % 2):
            continue
        # One observation-only request, one card-only request and both verdicts.
        if i % 16 in (1, 2, 3, 11):
            yield i, row


def command(q):
    name = s.NAMES[q["index"]]
    text = q["user"]
    cards = re.findall(
        rf"^{name} exhibit\. Sample month (\d{{4}}-\d{{2}})\. Catalog card (\d+)\.$",
        text,
        re.MULTILINE,
    )
    tag = q["gold"]
    if tag == s.FACT and not cards:
        return "FACT " + name
    if len(cards) != 1:
        raise ValueError("Missing or ambiguous subject card")
    month, card = cards[0]
    obs = re.findall(
        rf"^USGS {month}\. Maximum magnitude (\d+\.\d)\. Event \w+\.$",
        text,
        re.MULTILINE,
    )
    if tag == s.WEB and not obs:
        return "WEB " + month
    if len(obs) != 1 or tag not in (s.YES, s.NO):
        raise ValueError("Inconsistent observation")
    op, threshold = re.findall(r"(at least|less than) (\d+\.\d)\?", text)[0]
    if (float(obs[0]) >= float(threshold)) != (op == "at least"):
        answer = s.NO
    else:
        answer = s.YES
    if tag != answer:
        raise ValueError("Contradictory supplied verdict")
    return f"{answer} {card} {obs[0]}"


def config():
    return {
        "driver": checksum(SCRIPT),
        "examples": checksum(Path(s.__file__)),
        "inputs": s.read(s.READY)["digest"],
        "text": digest([(i, command(q)) for i, q in chosen()]),
        "tokenizer": checksum(s.tokenizer_path() / "tokenizer.json"),
    }


def validate(data):
    prior = s.checked()
    groups = Counter()
    points = set()
    table = {}
    for q, (i, v) in zip(data, chosen(), strict=True):
        idx = v["index"]
        tag = v["gold"]
        form = int(v["contrast"])
        if q["index"] != i or q["name"] != idx or q["form"] != form or q["kind"] != tag:
            raise ValueError("Changed task order")
        y = q["ids"]
        ids, _ = prior[i]
        if (
            not all(type(k) == int and 0 <= k < 131072 for k in y)
            or y[: len(s.WORDS[tag])] != s.WORDS[tag]
            or y[-1] != EOS
            or EOS in y[:-1]
            or not len(s.WORDS[tag]) + 1 < len(y) <= 24
            or len(ids) + len(y) > 512
        ):
            raise ValueError("Invalid response")
        if table.setdefault(tag, len(y)) != len(y):
            raise ValueError("Unpaired command lengths")
        for k in range(len(y)):
            key = tuple(ids + y[:k])
            if key in points:
                raise ValueError("Repeated prefix")
            points.add(key)
        groups[idx, form, tag] += 1
    expected = {
        (i, k, tag)
        for i in range(24)
        for k in (0, 1)
        if i < 12 or i % 2 == k
        for tag in TAGS
    }
    if (
        groups != Counter(expected)
        or len(points) + len(range(0, len(points), 60)) > 1536
    ):
        raise ValueError("Unbalanced or oversized panel")
    return data


def checked(file=READY):
    return validate(x.j.c.load(file, config()))


def assemble():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    prior = s.checked()
    rows = []
    for i, q in chosen():
        word = command(q)
        seq, target = s.base.transfer.encode(tok, {**q, "gold": word})
        if seq != prior[i][0] or tok.decode(target[:-1]).strip() != word:
            raise ValueError("Prefix or command changed")
        rows.append(
            {
                "index": i,
                "kind": q["gold"],
                "name": q["index"],
                "form": int(q["contrast"]),
                "ids": target,
            }
        )
    return validate(rows)


def run():
    if READY.is_file():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = assemble()
    x.j.c.save(READY, config(), rows, checked)
    print(
        "Confirmed synthetic command tokens",
        len(rows),
        sum(len(q["ids"]) for q in rows),
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "command-prefixes",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--command-prefixes"),
        (s.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
