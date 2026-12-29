"""Cross a free first token with completion to distinguish choice from stopping."""

import rule_strength as m
import writer_cross as cross
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = m.r.ROOT / "end"
DONE = ROOT / "complete.json"
FILES = (m.BASE, m.DOUBLE)
LABELS = {m.BASE: "Signed", m.DOUBLE: "Double"}
LIMIT = 24
KINDS = ("correct", "extra", "wrong", "timeout")


def job():
    from campaign import Work

    return Work(
        "rule-end",
        DONE,
        ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py", "rule_end.py"),
        (m.DONE, *(b.marker(k, LIMIT) for b in m.PANELS.values() for k in FILES)),
    )


def config():
    cfg, data = m.verified()
    docs = {}
    prompts = {}
    for label, b in m.PANELS.items():
        ids = b.verified(read(b.INPUTS))[LIMIT]
        prompts[label] = [ids[m.r.live.DIRECT, q.prompt] for q in b.questions()]
        docs[label] = {k: b.checked(k, LIMIT)[0]["rows"] for k in FILES}
    return (
        {
            "version": 1,
            "files": {
                m.BASE: cfg["signed_source"],
                m.DOUBLE: data["files"][m.DOUBLE]["sha256"],
            },
            "source": digest(docs),
            "prompts": digest(prompts),
            "budget": LIMIT,
            "batch": cross.live.BATCH,
        },
        prompts,
        docs,
    )


def classify(text, done, answer):
    if not done:
        return "timeout"
    guess = text.strip().casefold()
    if guess == answer.casefold():
        return "correct"
    return "extra" if guess.startswith(answer.casefold()) else "wrong"


def finish(first, tail):
    if (
        type(first) is not int
        or first < 0
        or first == 2
        or not 0 < len(tail["tokens"]) <= LIMIT - 1
        or tail["tokens_predicted"] != len(tail["tokens"])
    ):
        raise ValueError("Invalid continuation")
    return {
        **tail,
        "tokens": [first, *tail["tokens"]],
        "tokens_predicted": 1 + tail["tokens_predicted"],
    }


def generate(client, inputs, qs, first=None):
    if len(qs) != len(inputs) or first is not None and len(first) != len(qs):
        raise ValueError("Incomplete inputs")
    results = []
    for i in range(0, len(inputs), client.slots):
        batch = inputs[i : i + client.slots]
        if first is None:
            replies = client.complete(batch, LIMIT, cache_prompt=False)
        else:
            tokens = first[i : i + len(batch)]
            seqs = [
                prompt + [x] for prompt, x in zip(batch, tokens, strict=True) if x != 2
            ]
            tails = iter(
                client.complete(seqs, LIMIT - 1, cache_prompt=False) if seqs else ()
            )
            replies = [
                finish(x, next(tails))
                if x != 2
                else {
                    "tokens": [2],
                    "stop_type": "eos",
                    "truncated": False,
                    "tokens_predicted": 1,
                }
                for x in tokens
            ]
            if next(tails, None) is not None:
                raise ValueError("Unexpected sample")
        for record, q in zip(replies, qs[i : i + len(batch)], strict=True):
            answer, n, done = client.decode(record, LIMIT)
            results.append(
                (
                    record["tokens"][0],
                    digest(record["tokens"]),
                    classify(answer, done, q.answer),
                    (answer, n + int(done), done),
                )
            )
    return results


def trial(cfg, prompts, docs):
    result = {label: {} for label in m.PANELS}
    original = {}
    for k in FILES:
        with cross.server(k, cfg["files"][k], ROOT / (k + "-native.log")) as (
            _,
            reader,
        ):
            for label, b in m.PANELS.items():
                before = generate(reader, prompts[label], b.questions())
                original[k, label] = before
                result[label][k] = {
                    "native": [v[2] for v in before],
                    "repeated": sum(
                        v[3] == (d["pred"], d["length"], d["done"])
                        for v, d in zip(before, docs[label][k], strict=True)
                    ),
                }
        print(k, "first choices", flush=True)
    for k in FILES:
        with cross.server(k, cfg["files"][k], ROOT / (k + "-end.log")) as (_, reader):
            for label, b in m.PANELS.items():
                for start in FILES:
                    src = original[start, label]
                    choices = [v[0] for v in src]
                    after = generate(reader, prompts[label], b.questions(), choices)
                    result[label][start][k] = [v[2] for v in after]
                    if k == start:
                        result[label][start]["self"] = sum(
                            v[1] == w[1] for v, w in zip(src, after, strict=True)
                        )
                # Verify the engine returned to the same state after a change of prefix.
                count = reader.slots
                repeat = generate(reader, prompts[label][:count], b.questions()[:count])
                if repeat != original[k, label][:count]:
                    raise ValueError("Unstable first batch after prefix intervention")
        print(k, "continuation checked", flush=True)
    return result


def validate(data):
    if set(data) != set(m.PANELS):
        raise ValueError("Missing panel")
    for panel in data.values():
        if set(panel) != set(FILES):
            raise ValueError("Missing first file")
        for v in panel.values():
            if (
                set(v) != {"native", "self", "repeated", *FILES}
                or any(
                    type(v[k]) is not int or not 0 <= v[k] <= 144
                    for k in ("self", "repeated")
                )
                or any(
                    len(v[k]) != 144 or set(v[k]) - set(KINDS)
                    for k in ("native", *FILES)
                )
            ):
                raise ValueError("Invalid outcome")


def checked():
    doc = read(DONE)
    if config()[0] != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed ending experiment")
    validate(doc["data"])
    return doc["data"]


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, prompts, docs = config()
    data = trial(cfg, prompts, docs)
    if cfg != config()[0]:
        raise ValueError("Changed source")
    validate(data)
    write(DONE, {"data": data, "config": cfg, "digest": digest(data)})
    checked()


def pairs(status):
    if len(status) != 144 or set(status) - set(KINDS):
        raise ValueError("Wrong panel")
    return {
        i // 2
        for i in range(0, len(status), 2)
        if status[i] == status[i + 1] == "correct"
    }


def report():
    if not DONE.exists():
        return []
    from rule_structure_report import interval

    rows, comparisons = [], []
    for label, values in checked().items():
        for first in FILES:
            data = values[first]
            orig = pairs(data[first])
            b = m.PANELS[label]
            previous = [
                classify(d["pred"], d["done"], q.answer)
                for d, q in zip(
                    b.checked(first, 24)[0]["rows"], b.questions(), strict=True
                )
            ]
            stable = {
                i // 2
                for i in range(0, 144, 2)
                if previous[i : i + 2]
                == data["native"][i : i + 2]
                == data[first][i : i + 2]
            }
            alt = next(k for k in FILES if k != first)
            changed = pairs(data[alt])
            deltas = [
                sum((i in changed) - (i in orig) for i in range(j, j + 6))
                for j in range(0, 72, 6)
            ]
            comparisons.append(
                row(
                    label,
                    LABELS[first],
                    LABELS[alt],
                    interval(deltas),
                    len(stable),
                    len((changed - orig) & stable),
                    len((orig - changed) & stable),
                    len(changed - pairs(previous)),
                    len(pairs(previous) - changed),
                    len(changed - pairs(data["native"])),
                    len(pairs(data["native"]) - changed),
                )
            )
            for last in (first, *[k for k in FILES if k != first]):
                v = data[last]
                now = pairs(v)
                rows.append(
                    row(
                        label,
                        LABELS[first],
                        LABELS[last],
                        data["repeated"],
                        data["self"],
                        len(pairs(data["native"])),
                        v.count("correct"),
                        v.count("extra"),
                        v.count("timeout"),
                        len(now),
                        len(now - orig),
                        len(orig - now),
                    )
                )
    return [
        "### Does the signal that starts the reply also finish it?",
        "",
        "The [first-token test](ACTIVATIONS.md#does-amplification-help-the-first-token-and-hurt-the-rest) preserves the model’s original first token, then generates up to 23 more. Repeated counts identical text, length and completion status in the original and new full runs. Self counts identical token sequences when the same file resumes. Native counts pairs in the new full run. Right, Extra and Timeout count individual replies. Extra starts with the right name but fails exact matching. Changes use the resumed same-file control.",
        "",
        "| Panel | First | Finish | Repeated /144 | Self /144 | Native /72 | Right | Extra | Timeout | Pairs /72 | Gain | Loss |",
        "|---|---|---|" + "---:|" * 9,
        *rows,
        "",
        "Each interval resamples the twelve underlying puzzle families and compares with the same-file resumption. Stable restricts to pairs with the same outcome category on both questions in the original run, native replay and same-file resumption. These categories distinguish exact, extra text, other wrong and timeout. The final columns compare with each uninterrupted baseline on all pairs.",
        "",
        "| Panel | First | Finish | 95% interval | Stable /72 | Stable gain | Stable loss | Original gain | Original loss | Native gain | Native loss |",
        "|---|---|---|" + "---:|" * 8,
        *comparisons,
        "",
    ]


if __name__ == "__main__":
    run()
