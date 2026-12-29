"""Produce disjoint calibration families with full verified responses."""

import rule_band as band
import rule_span_inputs as spans
import verb_style
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = spans.ROOT / "sequence"
DONE = ROOT / "inputs.json"
KINDS = ("database", "web", "verdict", "logic", "riddle")
PER_SPLIT = 36


def job():
    from campaign import Work

    return Work(
        "rule-sequence-inputs",
        DONE,
        ("./torch-run", "rule_sequence_inputs.py"),
        (spans.DONE, band.SCAN),
    )


def lessons():
    examples = verb_style.lessons()
    checks = band.training()
    groups = []
    for part in (0, 1):
        rows = []
        for i in range(6):
            for label, kind in enumerate(("database", "database", "web", "verdict")):
                ex = examples[part][i * 16 + label * 4 + part]
                ref = checks[part][i * (8 if not part else 16) + part * 8 + label]
                if (
                    ex["system"],
                    ex["user"],
                    band.WORDS.index(ex["gold"].split()[0]),
                ) != ref:
                    raise ValueError("Changed demonstration")
                rows.append((kind, ex))
        groups.append(rows)
    return groups


def config():
    cfg, epochs, _ = spans.training()
    cards = lessons()
    return (
        {
            "version": 1,
            "old": digest(read(spans.DONE)),
            "work": cfg,
            "commands": digest(cards),
            "kinds": list(KINDS),
        },
        epochs,
        cards,
    )


def validate(data):
    if len(data) != 2:
        raise ValueError("Expected both splits")
    prompts = set()
    for panel in data:
        if [x[0] for x in panel] != [
            *["database", "database", "web", "verdict"] * 6,
            *["logic"] * 6,
            *["riddle"] * 6,
        ]:
            raise ValueError("Changed families")
        for kind, prompt, target in panel:
            if (
                not 2 <= len(target) <= 96
                or len(prompt) < 3
                or len(prompt) + len(target) - 1 > 512
                or any(
                    type(x) is not int or not 0 <= x < 131072
                    for x in (*prompt, *target)
                )
                or target.count(2) != 1
                or target[-1] != 2
                or tuple(prompt) in prompts
            ):
                raise ValueError("Malformed or repeated example")
            prompts.add(tuple(prompt))
            if kind in KINDS[:3]:
                if prompt[-4:] != [34, 35, 6566, 1058] or len(target) > 24:
                    raise ValueError("Unexpected request")
            else:
                if prompt[-1] != 34:
                    raise ValueError("Missing work")
                spans.fresh.work.split(target)


def checked():
    doc = read(DONE)
    if doc["config"] != config()[0] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed inputs")
    validate(doc["data"])
    return doc["data"]


def run():
    from transformers import AutoTokenizer

    import paired_stream as p

    cfg, epochs, cards = config()
    live = spans.j.g.t.r.b.m.r.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    work = spans.fresh.work
    examples = work.encoded(tok, epochs, work.VALID)
    if digest(examples) != cfg["work"]["tokenized"]:
        raise ValueError("Different puzzle responses")
    data = []
    for part, group in enumerate(cards):
        rows = [[kind, *p.f.s.n.transfer.encode(tok, ex)] for kind, ex in group]
        for kind in KINDS[3:]:
            for pair in spans.pairs(epochs[0], kind)[3 * part : 3 * part + 3]:
                rows.extend(
                    [kind, prompt, target] for prompt, target in examples[0][pair]
                )
        data.append(rows)
    validate(data)
    ROOT.mkdir(parents=True, exist_ok=True)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified positions", [sum(len(x[2]) for x in panel) for panel in checked()])


if __name__ == "__main__":
    run()
