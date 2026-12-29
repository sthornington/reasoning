"""Change the history for half the web requests without changing any action targets."""

import rule_recover_lessons as original
from inquiry import write
from skills_probe import digest
from width_study import read

r = original.tools.r
DONE = original.m.ROOT / "open.json"
PLACEMENTS = {"open-" + name: name for name in original.m.METHODS}


def job():
    from campaign import Work

    return Work(
        "rule-recover-open-inputs",
        DONE,
        ("./torch-run", "rule_recover_open.py"),
        (original.DONE,),
    )


def revised(examples, catalog, batch):
    """Reconstruct a naturally supplied card using the same checked observation."""
    at = 1 + 6 * (batch % 2)
    item = examples[at]
    name = examples[at - 1]["gold"].removeprefix("FACT ")
    epoch = batch // 11
    archive = r.dictionary("name-fresh", epoch, [])
    i = archive.TOPICS.index(name)
    month = archive.MONTHS[name]
    query = {
        "name": name,
        "above": at == 1,
        "need": "web",
        "card": archive.NUMBERS[name],
        "month": month,
        "q": "\n".join(item["user"].splitlines()[:-3]),
    }
    old = r.e.prompt({**query, "need": "both"}, [("facts", name)], catalog, archive)
    if old != (item["system"], item["user"]) or item["gold"] != "WEB " + month:
        raise ValueError("Mismatched history")
    if not archive.CARDS[i].startswith(name + " exhibit."):
        raise ValueError("Wrong name")
    new = r.e.prompt(query, [], catalog, archive)
    turns = [
        [*r.e.parse(row["gold"], True, archive), 1] for row in examples[at : at + 2]
    ]
    if (
        turns[0][:2] != ["web", month]
        or turns[1][0] != "answer"
        or not r.e.score(query, turns, catalog, 24, archive)["minimal"]
    ):
        raise ValueError("Incorrect demonstration")
    if new[0] != old[0] or new[1].splitlines()[:-1] != [
        s for s in old[1].splitlines()[:-1] if s != "Action FACT " + name
    ]:
        raise ValueError("Evidence changed")
    return at, {**item, "user": new[1]}


def compare(before, after):
    if len(before) != original.STEPS:
        raise ValueError("Changed lesson count")
    for i, ((a, x), (b, y)) in enumerate(zip(before, after, strict=True)):
        if (
            x != y
            or len(a) != 12
            or [j for j, (lft, rgt) in enumerate(zip(a, b, strict=True)) if lft != rgt]
            != [1 + 6 * (i % 2)]
        ):
            raise ValueError("Unmatched demonstrations")
        if any(lft[1] != rgt[1] for lft, rgt in zip(a, b, strict=True)):
            raise ValueError("Changed target")


def checked(rebuild=False):
    doc = read(DONE)
    if doc["digest"] != digest(doc["data"]) or doc["original"] != digest(
        read(original.DONE)
    ):
        raise ValueError("Corrupt lesson set")
    compare(original.checked(rebuild), doc["data"])
    original.validate(doc["data"], read(original.m.inputs.DONE)["data"])
    return doc["data"]


def encode(tok):
    before = original.checked(True)
    catalog = read(r.e.SNAPSHOT)
    rows = original.material()[1]
    after = []
    for i, ((a, x), examples) in enumerate(zip(before, rows, strict=True)):
        at, item = revised(examples, catalog, i)
        b = list(a)
        if list(original.m.nt.transfer.encode(tok, examples[at])) != a[at]:
            raise ValueError("Source changed")
        b[at] = list(original.m.nt.transfer.encode(tok, item))
        after.append([b, x])
    compare(before, after)
    original.validate(after, read(original.m.inputs.DONE)["data"])
    return after


def run():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        original.states.live.LAB / original.m.base.b.o.t.SOURCE / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    after = encode(tok)
    write(
        DONE,
        {
            "original": digest(read(original.DONE)),
            "data": after,
            "digest": digest(after),
        },
    )
    checked()
    print("Verified", len(after), "updated web contexts")


if __name__ == "__main__":
    run()
