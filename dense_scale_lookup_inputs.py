"""Prepare paired lookup and completed histories on disjoint training and held names."""

import re
from functools import cache
from pathlib import Path

import dense_scale_command_trace as command
import dense_scale_source_card as c
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s, f, j, states = c.s, c.f, c.j, c.states
SCRIPT = Path(__file__)
ROOT = c.ROOT / "decision"
TOK = ROOT / "inputs.json"
COUNT = 96
TRAIN = "train"
TEST = "held"
GOLD = (*s.SOURCES, states.WORDS[states.YES][0], states.WORDS[states.NO][0])


def variants(system, lines):
    lines = lines.copy()
    extra = lines.pop(1)
    who = extra.split(" exhibit.")[0]
    if (
        len(lines) != 5
        or re.search(r"\b" + re.escape(who) + r"\b", " ".join(lines))
        or extra.split(" month ")[1].split(".")[0] in " ".join(lines)
    ):
        raise ValueError("Extra record could answer the question")
    note = extra.replace(" exhibit. Sample month ", " building. Repair date ").replace(
        ". Catalog card ", ". Service note "
    )
    if note == extra or "Service note " not in note:
        raise ValueError("Unmatched service note")

    def render(parts):
        return s.mac_core.render(system, "\n".join(parts))

    return [
        render(lines),
        *(render([*lines[:i], x, *lines[i:]]) for i in (1, 3) for x in (extra, note)),
    ]


@cache
def cases():
    result = []
    for i, q in enumerate(states.panel()):
        if q["contrast"] and i % 8 < 4:
            result.append(
                (
                    i,
                    states.WORDS[q["gold"]][0],
                    variants(q["system"], q["user"].splitlines()),
                )
            )
    if (
        len(result) != 2 * COUNT
        or len({q for _, _, qs in result for q in qs}) != 10 * COUNT
    ):
        raise ValueError("Missing or duplicate factorial requests")
    for k, (i, y, _) in enumerate(result):
        if (
            (i < states.HALF) != (k < COUNT)
            or i % 8 != k % 4
            or (y not in GOLD[2:] if k % 4 == 3 else y != GOLD[int(k % 4 == 2)])
        ):
            raise ValueError("Changed relevance labels")
    return result


def config():
    return {
        "code": checksum(SCRIPT),
        "panel": digest(cases()),
        "states": read(states.READY)["digest"],
        "card": read(c.TOK)["digest"],
        "tokenizer": checksum(states.tokenizer_path() / "tokenizer.json"),
    }


@cache
def validate_ids():
    return checked()


def checked(file=TOK):
    seq = j.c.load(file, config())
    orig = states.checked()
    ref = iter(c.checked_tokens()[: 5 * c.ROWS])
    if (
        len(seq) != 2 * COUNT
        or len({tuple(x) for part in seq for x in part}) != 10 * COUNT
    ):
        raise ValueError("Missing or repeated tokens")
    for (i, gold, _), part in zip(cases(), seq, strict=True):
        if (
            len(part) != 5
            or len(part[0]) >= len(part[1])
            or len({len(x) for x in part[1:]}) != 1
        ):
            raise ValueError("Unequal card and note lengths")
        if [part[1], gold] != orig[i] or any(
            x[:2] != [1, 17] or x[-4:] != [34, 35, 6566, 1058] or len(x) > 512
            for x in part
        ):
            raise ValueError("Changed original request")
        if i >= states.HALF and i % 8 < 3 and part != [next(ref) for _ in range(5)]:
            raise ValueError("Different held interventions")
    if next(ref, None) is not None:
        raise ValueError("Missing held history")
    return seq


def encode():
    from tokenizers import Tokenizer

    if TOK.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(states.tokenizer_path() / "tokenizer.json"))
    seq = [
        [tokenizer.encode(text, add_special_tokens=False).ids for text in parts]
        for _, _, parts in cases()
    ]
    j.c.save(TOK, config(), seq, checked)
    print("Verified disjoint quartet panels", len(seq), flush=True)


@cache
def samples(part):
    ids = validate_ids()
    if part == TRAIN:
        seq = [q for panel in ids[:COUNT] for q in panel[:3]]
        used = {tuple(q) for q in seq}
        ends = [
            q
            for i, (q, _) in enumerate(states.checked()[: states.HALF])
            if i % 8 in (3, 5, 6, 7) and tuple(q) not in used
        ]
        prompts = f.d.tr.inputs()["train"]
        rows, requests = command.manifest()
        later = [
            x
            for r, x in zip(
                rows[: command.TRAIN], requests[: command.TRAIN], strict=True
            )
            if r[4] != "opening"
        ]
        if [len(x) for x in [seq, ends, prompts, later]] != [288, 168, 288, 744]:
            raise ValueError("Changed guards")
        seq = seq + ends + prompts + later
    elif part == TEST:
        seq = [q for panel in ids[COUNT:] for q in panel]
        used = {tuple(q) for q in seq}
        seq.extend(
            q
            for i, (q, _) in enumerate(states.checked()[states.HALF :])
            if i % 8 in (3, 5, 6, 7) and tuple(q) not in used
        )
        if len(seq) != 648 or set(map(tuple, seq)) & set(map(tuple, samples(TRAIN))):
            raise ValueError("Problem overlap")
    else:
        raise ValueError("Unexpected panel")
    if len(set(map(tuple, seq))) != len(seq) or any(
        q[:2] != [1, 17] or len(q) > 512 for q in seq
    ):
        raise ValueError("Unexpected training or guard tokens")
    return seq


def job():
    from campaign import Work

    return Work(
        "lookup-quartets",
        TOK,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--lookup-quartets"),
        (states.READY, c.TOK),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        encode()
