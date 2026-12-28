"""Let a second adapter review a draft's final digit without any gold prefix."""

import argparse
import re
import time
from contextlib import contextmanager

import digit_align as other
import digit_completion as d
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

live = d.sc.live
ROOT = d.ROOT / "review"
DONE = ROOT / "result.json"
REPEAT = ROOT / "repeat.json"
SECOND = ROOT / "repeat_tokens.json"
ARMS = ("small", "units-real")
DIGITS = list(range(1048, 1058))
CONDITIONS = ("provided", "unaided")


def config(replica=False):
    return {
        "version": 1,
        "arms": {k: d.config(k) for k in ARMS},
        "budget": live.BUDGET,
        "digits": DIGITS,
        "tokens": other.PINNED if replica else d.c.PINNED,
        "limit": d.LIMIT,
    }


def request(prompt, suffix, text, done):
    """Prepare review only if we can verify a numeric draft at the end of the stream."""
    if not done or not re.fullmatch("[0-9]{2,}", text):
        return None
    tail = [DIGITS[int(s)] for s in text] + [2]
    if suffix[-len(tail) :] != tail:
        return None
    return prompt + suffix[:-2]


def revise(text, reply):
    # Require one digit followed by EOS, otherwise retain the original answer.
    if len(reply) != 2 or reply[0] not in DIGITS or reply[1] != 2:
        return text
    return text[:-1] + str(DIGITS.index(reply[0]))


@contextmanager
def server(k, cfg):
    model, adapter = d.state_tools.adapter_files(d.sc.ALL[k])

    def check():
        if (
            checksum(model) != cfg["arms"][k]["model"]
            or checksum(adapter) != cfg["arms"][k]["adapter"]
        ):
            raise ValueError("Wrong review checkpoints")

    check()
    with (
        (ROOT / (k + ".log")).open("w") as log,
        live.server(
            model,
            str(live.BINS / "llama-server"),
            slots=live.BATCH,
            log=log,
            show_buffers=True,
            context_per_slot=live.pr.CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        live.verify_adapter(client, adapter)
        live.pr.check_template(client)
        # Token IDs come from the local tokenizer, independently of the answers.
        for i, t in enumerate(DIGITS):
            if client.request("/detokenize", {"tokens": [t]})["content"] != str(i):
                raise ValueError("Changed digit encoding")
        yield (
            live.pr.Portable(client, live.BATCH, "direct"),
            live.pr.Portable(client, live.BATCH, "deliberating"),
        )
        live.verify_adapter(client, adapter)
    check()


def draft(direct, engine, prompts, condition):
    texts = []
    ready = {}
    start = time.monotonic()
    for i in range(0, len(prompts), live.BATCH):
        batch = prompts[i : i + live.BATCH]
        paths = []
        if condition == "unaided":
            replies = live.reserve.generate(engine, direct, batch, traces=paths)
            values = [(out.text, out.done) for out in replies]
        elif condition == "provided":
            raw = direct.complete(batch, d.LIMIT)
            paths = [out["tokens"] for out in raw]
            values = [
                (text, done)
                for text, _, done in (direct.decode(out, d.LIMIT) for out in raw)
            ]
        else:
            raise ValueError("Unknown draft")
        for q, ids, (text, done) in zip(batch, paths, values, strict=True):
            candidate = request(q, ids, text, done)
            if candidate is not None:
                ready[len(texts)] = candidate
            texts.append(text if done else "")
    return {
        "draft": texts,
        "draft_seconds": time.monotonic() - start,
        "eligible": list(ready),
    }, ready


def review(direct, base, ready):
    start = time.monotonic()
    result = base.copy()
    keys = list(ready)
    for i in range(0, len(keys), live.BATCH):
        idx = keys[i : i + live.BATCH]
        replies = direct.complete([ready[j] for j in idx], 2)
        for j, out in zip(idx, replies, strict=True):
            direct.decode(out, 2)
            result[j] = revise(base[j], out["tokens"])
    return {"texts": result, "seconds": time.monotonic() - start}


def score(data, replica=False):
    examples = other.panel() if replica else d.c.prompts()
    answers = [a for _, _, a in examples[d.c.f.SPLIT :]]
    if set(data) != set(CONDITIONS):
        raise ValueError("Missing condition")
    result = {}
    for mode, rec in data.items():
        base = rec["draft"]
        eligible = set(rec["eligible"])
        if (
            len(base) != len(answers)
            or not eligible.issubset(range(len(base)))
            or len(eligible) != len(rec["eligible"])
            or not 0 < rec["draft_seconds"] < 1e5
        ):
            raise ValueError("Missing replies")
        result[mode] = {}
        for k in ("draft", *ARMS):
            rows = base if k == "draft" else rec[k]["texts"]
            if k != "draft" and not 0 < rec[k]["seconds"] < 1e5:
                raise ValueError("Invalid duration")
            changed = set()
            hits = set()
            for j, (orig, got, a) in enumerate(zip(base, rows, answers, strict=True)):
                if got != orig:
                    if (
                        j not in eligible
                        or not re.fullmatch("[0-9]{2,}", got)
                        or not re.fullmatch("[0-9]{2,}", orig)
                        or orig[:-1] != got[:-1]
                    ):
                        raise ValueError("Edit beyond the last digit")
                    changed.add(j)
                if got == a:
                    hits.add(j)
            result[mode][k] = (
                hits,
                {i // 2 for i in hits if i % 2 == 0 and i + 1 in hits},
                changed,
            )
    return result


def checked(replica=False):
    doc = read(REPEAT if replica else DONE)
    if doc["config"] != config(replica) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Different review")
    return score(doc["data"], replica), doc["data"]


def run(replica=False):
    cfg = config(replica)
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = d.cached(file=SECOND, pin=other.PINNED) if replica else d.cached()
    data, ready = {}, {}
    # Drop all reference answer digits before the initial forward pass.
    with server("small", cfg) as (direct, engine):
        for mode in CONDITIONS:
            prompts = [x[: p[int(mode == "provided")] + 1] for x, p, _ in rows]
            if mode == "unaided" and any(x[-1] != 34 for x in prompts):
                raise ValueError("Wrong opening position")
            data[mode], ready[mode] = draft(direct, engine, prompts, mode)
            data[mode]["small"] = review(direct, data[mode]["draft"], ready[mode])
            print(mode, "drafts", len(ready[mode]), flush=True)
    with server("units-real", cfg) as (direct, _):
        for mode in CONDITIONS:
            data[mode]["units-real"] = review(direct, data[mode]["draft"], ready[mode])
    expected = score(data, replica)
    if config(replica) != cfg:
        raise ValueError("Changed models")
    write(
        REPEAT if replica else DONE,
        {"config": cfg, "digest": digest(data), "data": data},
    )
    if checked(replica)[0] != expected:
        raise ValueError("Review mismatch")


def job():
    from campaign import Work

    return Work(
        "review-own-digits",
        DONE,
        (
            "flock",
            ".local/gpu.lock",
            "python3",
            "-u",
            "memory_watch.py",
            "digit_review.py",
        ),
        (d.marker("units-real"), d.marker("small")),
    )


def replication():
    from campaign import Work

    yield Work(
        "review-repeat-inputs",
        SECOND,
        ("./torch-run", "digit_review.py", "inputs"),
        (DONE,),
    )
    yield Work("review-repeat", REPEAT, (*job().command, "repeat"), (SECOND, DONE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", choices=("first", "repeat", "inputs"), default="first"
    )
    mode = parser.parse_args().mode
    if mode == "inputs":
        d.prepare(file=SECOND, cases=other.panel, pin=other.PINNED)
    else:
        run(mode == "repeat")
