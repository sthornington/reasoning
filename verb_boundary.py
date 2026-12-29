"""Diagnose first-action failures by intervening on one or two verb tokens only."""

import time

import channel_vote as vote
import rule_timed as t
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

live = t.m.r.live
ROOT = t.ROOT / "verbs"
VERBS = {"FACT": [19267, 4061], "WEB": [1488, 34112]}
BASES = {"signed": "Signed 2.69B", "24": "Sorted 2.69B", "19": "Sorted 2.39B"}
MODES = ("Free", "First token", "Whole verb")
KINDS = ("exact", "argument", "verdict", "other", "timeout")


def marker(key):
    if key not in BASES:
        raise ValueError("Unknown reference")
    return ROOT / (key + ".json")


def job(key):
    from campaign import Work

    return Work(
        "verb-boundary-" + key,
        marker(key),
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "verb_boundary.py",
            key,
        ),
        (t.DONE, t.INPUTS, *((vote.slots.done(int(key)),) if key != "signed" else ())),
    )


def inputs():
    prompts = read(t.INPUTS)
    expected = [x["gold"] for x in t.lessons()]
    if (
        digest(prompts) != t.TOKENS
        or len(prompts) != len(expected)
        or len(prompts) != 60
        or [v.split()[0] for v in expected[12:36]] != ["FACT"] * 12 + ["WEB"] * 12
        or any(ids[0] not in p for p in prompts[:36] for ids in VERBS.values())
    ):
        raise ValueError("Changed request prompts")
    return prompts, expected


def parent(key):
    if key == "signed":
        path = t.m.t.path(t.m.BASE)
        cfg = t.config()[0]
        if cfg != read(t.DONE)["config"]:
            raise ValueError("Changed signed file")
        return path, cfg["model"]
    n = int(key)
    name = vote.sources(n)[0]
    return vote.m.path(name), vote.slots.checked(n)["files"][name]["sha256"]


def config(key):
    path, sha = parent(key)
    return path, {
        "model": sha,
        "tokens": t.TOKENS,
        "verbs": VERBS,
        "batch": 1,
        "budget": 24,
        "version": 2,
        "runtime": vote.m.runtime.checked(),
    }


def classify(text, done, gold):
    if not done:
        return "timeout"
    text = text.strip()
    if text == gold:
        return "exact"
    if text.split()[:1] in (["YES"], ["NO"]):
        return "verdict"
    if gold.split()[0] in VERBS and text.startswith(gold.split()[0]):
        return "argument"
    return "other"


def restore(prefix, record):
    ids = record["tokens"]
    if (
        record["tokens_predicted"] != len(ids)
        or not 1 <= len(ids) <= 24 - len(prefix)
        or len(prefix) > 2
        or 2 in prefix
        or prefix
        and prefix not in [v[: len(prefix)] for v in VERBS.values()]
    ):
        raise ValueError("Invalid prefix or budget")
    return {
        **record,
        "tokens": prefix + ids,
        "tokens_predicted": len(prefix) + len(ids),
    }


def generate(reader, prompts, expected, count):
    if count not in (0, 1, 2) or len(prompts) != len(expected):
        raise ValueError("Bad prompt intervention")
    scores, tokens = [], []
    for start in range(0, len(prompts), reader.slots):
        group = prompts[start : start + reader.slots]
        answers = expected[start : start + reader.slots]
        prefixes = [VERBS[g.split()[0]][:count] if count else [] for g in answers]
        seqs = [p + v for p, v in zip(group, prefixes, strict=True)]
        batch = reader.complete(seqs, 24 - count, cache_prompt=False)
        for v, r, gold in zip(prefixes, batch, answers, strict=True):
            full = restore(v, r)
            text, _, done = reader.decode(full, 24)
            tokens.append(full["tokens"])
            scores.append(classify(text, done, gold))
    return scores, tokens


def compare(reader):
    prompts, expected = inputs()
    original, ids = generate(reader, prompts, expected, 0)
    scores = [original]
    for count in (1, 2):
        scores.append(generate(reader, prompts[12:36], expected[12:36], count)[0])
    repeated, after = generate(reader, prompts, expected, 0)
    if repeated != original or after != ids:
        changed = sum(x != y for x, y in zip(ids, after, strict=True))
        raise ValueError(f"Replaying unassisted generation changed {changed} responses")
    return scores


def validate(data):
    values = data["scores"]
    if (
        [len(v) for v in values] != [60, 24, 24]
        or any(set(v) - set(KINDS) for v in values)
        or not 0 < data["seconds"] < 1e5
        or set(data["buffers"]) != {"KV", "model", "compute"}
        or not all(0 < x < 1e5 for x in data["buffers"].values())
    ):
        raise ValueError("Incomplete request comparison")


def checked(key):
    doc = read(marker(key))
    if doc["config"] != config(key)[1] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed request comparison")
    validate(doc["data"])
    return doc["data"]


def run(key):
    file = marker(key)
    file.parent.mkdir(parents=True, exist_ok=True)
    path, cfg = config(key)
    log = file.with_suffix(".log")
    if checksum(path) != cfg["model"]:
        raise ValueError("Wrong model")
    with (
        log.open("w") as out,
        live.server(
            path,
            str(vote.m.runtime.SERVER),
            slots=cfg["batch"],
            log=out,
            show_buffers=True,
            context_per_slot=live.pr.CONTEXT,
        ) as client,
    ):
        live.pr.check_template(client)
        for label, seq in VERBS.items():
            if (
                client.request("/detokenize", {"tokens": seq})["content"].strip()
                != label
            ):
                raise ValueError("Changed verb encoding")
        reader = live.pr.Portable(client, cfg["batch"], "direct")
        before = time.monotonic()
        values = compare(reader)
        elapsed = time.monotonic() - before
    data = {
        "scores": values,
        "seconds": elapsed,
        "buffers": live.buffers(log.read_text(errors="replace")),
    }
    validate(data)
    if checksum(path) != cfg["model"] or cfg != config(key)[1]:
        raise ValueError("Changed file or inputs")
    write(file, {"config": cfg, "data": data, "digest": digest(data)})
    checked(key)
    print(key, [x.count("exact") for x in [values[0][12:36], *values[1:]]])


def stats(values):
    if len(values) != 24 or set(values) - set(KINDS):
        raise ValueError("Need matched command pairs")
    return [
        values[:12].count("exact"),
        values[12:].count("exact"),
        sum(a == b == "exact" for a, b in zip(values[:12], values[12:], strict=True)),
        *(values.count(k) for k in KINDS[1:]),
    ]


def report():
    rows = []
    for k, name in BASES.items():
        if marker(k).exists():
            values = checked(k)["scores"]
            for label, v in zip(MODES, [values[0][12:36], *values[1:]], strict=True):
                rows.append(row(name, label, *stats(v)))
    if not rows:
        return []
    return [
        "### Can the student finish a request after the verb?",
        "",
        "The [prefix intervention](ACTIVATIONS.md#could-the-model-finish-a-request-if-it-began-one) uses twelve paired decisions about what evidence is missing. The two tokens of each tool verb count against the same 24-token budget when supplied. Only Free chooses every token. Exact means the full command including the argument and spacing. Pairs require both requests to match. Argument counts replies starting with the correct verb but with an incorrect remainder. The last four columns count failures among 24 prompts. The unassisted replay had to reproduce every original token.",
        "",
        "| Model | Supplied | FACT /12 | WEB /12 | Pairs /12 | Argument | Verdict | Other | Timeout |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
