"""Replay unchanged and card-count-controlled checks through the deployed tokenizer."""

import argparse

import action_targets as a
import block_trade as z
import card_order_fit as order
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

e = order.e
LIMIT = 24
PINNED = "310acf60e9db6d00eab0b2a66e29afefcbb6c9fe9cc940272e8bf219737ad7c3"
VIEWS = {
    "Original": ("read3", "missing2", "wrong3"),
    "Three cards": ("read3", "missing3", "wrong3"),
    "Two cards": ("read2", "missing2", "wrong2"),
    "Two, last": ("read2last", "missing2", "wrong2last"),
    "Three, last": ("read3last", "missing3", "wrong3last"),
}


def panel():
    examples = order.lessons()[12:]
    cat = read(e.SNAPSHOT)
    result = {k: [] for group in VIEWS.values() for k in group}
    for q, others, wrong, commands in examples:
        name = q["name"]
        idx = list(e.task.TOPICS).index(name)
        distract = e.task.TOPICS[(idx + 3) % len(e.task.TOPICS)]
        if distract in (name, *others) or len(others) != 2:
            raise ValueError("Incorrect distractor")
        for tag, items in result.items():
            count = 2 if "2" in tag else 3
            if tag.startswith("missing"):
                cards = [distract, *others] if count == 3 else list(others)
                command = commands[0]
            else:
                cards = [name] + others[: count - 1]
                if tag.endswith("last"):
                    cards = cards[1:] + cards[:1]
                command = commands[1 if tag.startswith("wrong") else 2]
            observation = wrong if tag.startswith("wrong") else q["month"]
            lines = [
                q["q"],
                *(e.source_text(cat, "facts", k) for k in cards),
                e.source_text(cat, "web", observation),
            ]
            system, user = e.prompt(
                {**q, "q": "\n".join(lines), "need": "both"}, [], cat
            )
            items.append({"system": system, "user": user, "gold": command})
    expected = [r for i, r in enumerate(a.examples()) if i % 24 >= 12]
    if [q for k in VIEWS["Original"] for q in result[k]] != expected:
        raise ValueError("Original check changed")
    if len({q["user"] for g in result.values() for q in g}) != 120:
        raise ValueError("Missing or duplicated prompt")
    return result


def flat():
    return [q for group in panel().values() for q in group]


def signature(tok):
    import transfer

    seq = [transfer.encode(tok, q) for q in flat()]
    return digest([(p, t[0]) for p, t in seq])


def files(n):
    return [z.w.pg.base(n)] + [z.keys(n, k)[0] for k in a.GUIDES]


def marker(k):
    n = z.t.role(k)[0]
    if k not in files(n):
        raise ValueError("Unknown card-count condition")
    return z.t.ROOT / "card-count" / k / "check.json"


def config(k):
    marker(k)
    return {
        "model": z.t.checked(k)["sha256"],
        "limit": LIMIT,
        "tokens": PINNED,
        "questions": digest(panel()),
        "version": 1,
    }


class Openings:
    def __init__(self):
        self.values = {}

    def add(self, prompt, tokens):
        if prompt in self.values or not tokens:
            raise ValueError("Repeated prompt or empty completion")
        self.values[prompt] = tokens[0]


async def evaluate(model, mode, items=None):
    if mode != "direct" or items is not None or e.pr.MODES[mode] != LIMIT:
        raise ValueError("Changed policy")
    examples = flat()
    prompts = [(x["system"], x["user"]) for x in examples]
    engine = model.engine
    actual = Openings()
    engine.branches = actual
    try:
        replies = model.generate(prompts, LIMIT)
    finally:
        engine.branches = None
    token = {
        s: engine.client.request(
            "/tokenize",
            {"content": " " + s, "add_special": False, "parse_special": True},
        )["tokens"][0]
        for s in {x["gold"] for x in examples}
    }
    if (
        digest(
            [
                (engine.ids[p], token[x["gold"]])
                for p, x in zip(prompts, examples, strict=True)
            ]
        )
        != PINNED
    ):
        raise ValueError("Deployed inputs differ from native tokenization")
    out = []
    for prompt, x, (answer, _, done) in zip(prompts, examples, replies, strict=True):
        gold = x["gold"]
        correct = e.parse(gold, True)
        given = e.parse(answer, done)
        if correct[0] not in ("web", "facts", "answer"):
            raise ValueError("Unparseable expected action")
        out.append(
            [
                actual.values[prompt] == token[gold],
                given[0] == correct[0],
                given == correct,
            ]
        )
    return out


def unpack(rows):
    if len(rows) != 120 or any(
        len(r) != 3 or any(type(v) is not bool for v in r) or (r[2] and not r[1])
        for r in rows
    ):
        raise ValueError("Incomplete command replay")
    return {
        key: rows[i * 12 : (i + 1) * 12]
        for i, key in enumerate(
            dict.fromkeys(name for view in VIEWS.values() for name in view)
        )
    }


def tally(book, view, column):
    hits = [[r[column] for r in book[tag]] for tag in VIEWS[view]]
    return [
        *map(sum, hits),
        sum(b and c for _, b, c in zip(*hits, strict=True)),
        sum(all(triple) for triple in zip(*hits, strict=True)),
    ]


def checked(k):
    doc = read(marker(k))
    data = doc["data"]
    cost = data["cost"]
    if (
        doc["spec"] != config(k)
        or doc["digest"] != digest(data)
        or not 0 < cost["seconds"] < 1e4
        or set(cost["buffers"]) != {"model", "KV", "compute"}
    ):
        raise ValueError("Unverified replay")
    return unpack(data["rows"])


def run(k):
    cfg = config(k)
    rows, cost = e.run_student(k, "direct", marker(k).parent, evaluate_panel=evaluate)
    data = {"rows": rows, "cost": cost}
    if cfg != config(k):
        raise ValueError("Changed source")
    unpack(rows)
    write(marker(k), {"data": data, "spec": cfg, "digest": digest(data)})
    book = checked(k)
    for label in VIEWS:
        print(k, label, tally(book, label, 0), tally(book, label, 2), flush=True)


def job(k):
    from campaign import Work

    return Work(
        "card-count-" + k,
        marker(k),
        (
            "flock",
            ".local/gpu.lock",
            ".local/research-tools/bin/python",
            "-u",
            "memory_watch.py",
            "card_parity.py",
            k,
        ),
        (z.t.receipt(k),),
    )


def report():
    body = []
    for n in z.t.WIDTHS:
        for k in files(n):
            if not marker(k).exists():
                continue
            book = checked(k)
            native = None
            if k != z.w.pg.base(n):
                native = [r[1] for r in z.checked(k)["openings"]]
            for view, tags in VIEWS.items():
                exact = tally(book, view, 0)
                typed = tally(book, view, 1)
                correct = tally(book, view, 2)
                diff = "–"
                if native is not None and view == "Original":
                    diff = sum(
                        x != y
                        for x, y in zip(
                            native,
                            [r[0] for tag in tags for r in book[tag]],
                            strict=True,
                        )
                    )
                body.append(row(z.t.FILES[k], view, diff, *exact, typed[-2], *correct))
    if not body:
        return []
    return [
        "### Did the student count cards instead of identifying the missing one?",
        "",
        "The [deployed replay](ACTIVATIONS.md#did-the-student-count-cards-instead-of-identifying-the-missing-one) holds twelve questions, measurements and target commands fixed. Original uses three cards for verdict and web cases and two for a missing card. Other rows keep the card count equal across all cases. Last moves the relevant card to the end when present. Only the opening turn is scored. No search is executed.",
        "",
        "Changed counts how often exact first-token correctness differs from the internal check on the same 36 inputs. The two runtimes also differ in batching. All other counts are out of twelve. Both requires the two requests for the same question. Types counts parsed requests even with wrong arguments. Command requires the correct argument or a complete supported verdict. All requires success in all three states.",
        "",
        "| File | Layout | Changed /36 | Token verdict | Token facts | Token web | Token both | Token all | Types both | Command verdict | Command facts | Command web | Command both | Command all |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *body,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key")
    run(cli.parse_args().key)
