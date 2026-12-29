"""Training-only openings, calculation prefixes and decision boundaries for depth selection."""

import rule_fresh as fresh
import rule_joint as j
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = j.ROOT / "span"
DONE = ROOT / "prefixes.json"
KINDS = ("general", "tools", "logic", "riddle")


def job():
    from campaign import Work

    return Work(
        "rule-span-inputs",
        DONE,
        ("./torch-run", "rule_span_inputs.py"),
        (j.DONE, fresh.fit.marker(fresh.work.VALID)),
    )


def training():
    cfg, pairs = fresh.fit.configuration(fresh.work.VALID)
    epochs = fresh.work.lessons(pairs)
    excluded = fresh.disjoint(epochs, fresh.fresh.panel()[0])
    _, groups, _ = j.config()
    anchors = [
        [(kind, seq, n) for kind, _, seq, _, n in group if kind in ("tools", "general")]
        for group in groups
    ]
    return (
        {
            "version": 1,
            "examples": digest(epochs),
            "tokenized": cfg["process_tokens"],
            "disjoint": excluded,
            "other": digest(anchors),
        },
        epochs,
        anchors,
    )


def pairs(examples, skill):
    used = set()
    ids = []
    for i, pair in enumerate(examples):
        if len(pair) != 2:
            raise ValueError("Expected training pairs")
        uid = pair[0][0]
        if not uid.startswith("train-" + skill + "-"):
            continue
        family = uid.rsplit("-", 2)[0]
        if any(v[0].rsplit("-", 1)[0] != uid.rsplit("-", 1)[0] for v in pair):
            raise ValueError("Mixed counterfactual")
        if family not in used:
            ids.append(i)
            used.add(family)
        if len(ids) == 6:
            return ids
    raise ValueError("Too few independent families")


def puzzle(pair):
    if len(pair) != 2:
        raise ValueError("Missing opposite answer")
    work = [fresh.work.split(target) for _, target in pair]
    offset = fresh.fit.distinguishing(work[0][1], work[1][1])
    for (prompt, target), (closing, _) in zip(pair, work, strict=True):
        mid = (closing - 1) // 2
        if mid < 1 or prompt[-1] != 34:
            raise ValueError("Invalid calculation")
        yield [prompt, prompt + target[:mid], prompt + target[: closing + offset]]


def prepare(epochs, encoded, anchors):
    data = []
    for part, group in enumerate(anchors):
        rows = []
        for kind, seq, n in group:
            start = len(seq) - n + 1
            prefixes = [seq[:start]]
            if kind == "tools":
                prefixes.extend([seq[: start + (n - 1) // 2], seq])
            rows.append([kind, prefixes])
        for kind in KINDS[2:]:
            chosen = pairs(epochs[0], kind)
            for index in chosen[3 * part : 3 * part + 3]:
                rows.extend([kind, p] for p in puzzle(encoded[0][index]))
        data.append(rows)
    validate(data)
    return data


def validate(data):
    if len(data) != 2:
        raise ValueError("Expected distinct splits")
    seen = set()
    for rows in data:
        if [k for k, _ in rows] != ["general"] * 4 + ["tools"] * 6 + ["logic"] * 6 + [
            "riddle"
        ] * 6:
            raise ValueError("Changed task weighting")
        for kind, prefixes in rows:
            if len(prefixes) != (1 if kind == "general" else 3):
                raise ValueError("Missing positions")
            prev = []
            for seq in prefixes:
                if (
                    not 1 < len(seq) <= 512
                    or len(seq) <= len(prev)
                    or seq[: len(prev)] != prev
                    or any(type(v) is not int or not 0 <= v < 131072 for v in seq)
                    or tuple(seq) in seen
                ):
                    raise ValueError("Invalid or shared prefix")
                seen.add(tuple(seq))
                prev = seq


def checked():
    doc = read(DONE)
    if doc["config"] != training()[0] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Altered span inputs")
    validate(doc["data"])
    return doc["data"]


def run():
    from transformers import AutoTokenizer

    cfg, epochs, anchors = training()
    live = j.g.t.r.b.m.r.live
    tokenizer = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    encoded = fresh.work.encoded(tokenizer, epochs, fresh.work.VALID)
    if digest(encoded) != cfg["tokenized"]:
        raise ValueError("Different training targets")
    data = prepare(epochs, encoded, anchors)
    ROOT.mkdir(parents=True, exist_ok=True)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print(
        "Verified depth selection prefixes",
        [sum(len(v) for _, v in group) for group in checked()],
    )


if __name__ == "__main__":
    run()
