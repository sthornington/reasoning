"""Isolate listed-answer selection at the end of the same compact deliberation."""

import json
import math
import re
import sys
from pathlib import Path
from time import monotonic

import dense_whole as whole
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d = whole.d
live = d.L
reserve = live.reserve
ROOT = whole.ROOT / "listed"
SIZE = whole.SMALL
ORDER = (whole.BASE, whole.OUTCOME)
LIMIT = reserve.LIMIT


def marker(k):
    if k not in ORDER:
        raise ValueError(k)
    return ROOT / (k + ".json")


def options(question):
    names, _, _ = d.s.a.parse(question)
    return names


def grammar(names):
    if (
        len(names) != 4
        or len(set(names)) != 4
        or not all(re.fullmatch("[A-Za-z]+", x) for x in names)
    ):
        raise ValueError("Expected four distinct identifiers")
    return 'root ::= " "? (' + " | ".join(json.dumps(v) for v in sorted(names)) + ")"


def branch(tokens, state):
    # Keep only work up to the first close. An early EOS was already removed by reserve.generate.
    if state not in ("early", "limit", "closed") or 35 not in tokens:
        raise ValueError("Expected a work boundary")
    work = tokens[: tokens.index(35)]
    if (
        2 in work
        or len(work) + int(state == "early") > reserve.CAP
        or (state == "limit" and len(work) != reserve.CAP)
        or (state == "closed" and len(work) >= reserve.CAP)
    ):
        raise ValueError("Invalid work length")
    return work + reserve.END


def constrained(engine, prompt, names):
    raw = engine.client.request(
        "/completion",
        {
            "prompt": prompt,
            "temperature": 0,
            "n_predict": LIMIT,
            "return_tokens": True,
            "cache_prompt": False,
            "seed": 1917,
            "grammar": grammar(names),
        },
        timeout=360,
    )
    if isinstance(raw, list):
        (raw,) = raw
    text, _, done = engine.decode(raw, LIMIT)
    if not done or text not in names:
        raise ValueError("Grammar did not return one listed answer")
    return [names.index(text), len(raw["tokens"])]


def config(k):
    return {
        "code": checksum(Path(__file__)),
        "deployment": whole.config(SIZE, k),
        "baseline": read(whole.marker(SIZE, k))["digest"],
        "options": digest([grammar(options(text)) for _, text in d.prompts()]),
        "limit": LIMIT,
    }


def checked(k, path=None):
    doc = read(path or marker(k))
    data = doc["data"]
    ref = whole.checked(SIZE, k)
    if (
        doc["config"] != config(k)
        or digest(data) != doc["digest"]
        or len(data["rows"]) != len(ref)
        or data["replay"] != digest(whole.replay(ref))
        or not all(0 < v < math.inf for v in data["seconds"])
        or len(data["seconds"]) != 3
    ):
        raise ValueError("Changed listed answer results")
    for (key, n, empty, prior), base in zip(data["rows"], ref, strict=True):
        if (
            key != base[0]
            or not 0 <= n <= reserve.CAP
            or (base[4] == "limit" and n != reserve.CAP)
            or n + int(base[4] == "early") + len(reserve.END) + prior[1] > live.BUDGET
            or any(
                type(i) is not int
                or i not in range(4)
                or type(length) is not int
                or not 1 <= length <= LIMIT
                for i, length in (empty, prior)
            )
        ):
            raise ValueError("Invalid choice record")
    return data


def measure(client, k, baseline):
    live.pr.check_template(client)
    gen = live.pr.Portable(client, live.BATCH, "deliberating")
    end = live.pr.Portable(client, live.BATCH, "direct")
    ids = d.ids()
    inputs = [ids[p] for p in d.prompts()]
    names = [options(text) for _, text in d.prompts()]
    start = monotonic()
    traces = []
    outputs = []
    for i in range(0, len(inputs), live.BATCH):
        replies = reserve.generate(gen, end, inputs[i : i + live.BATCH], traces=traces)
        for r in replies:
            outputs.append(
                [
                    baseline[len(outputs)][0],
                    r.text.strip() if r.done else "",
                    r.tokens,
                    r.done,
                    r.state,
                ]
            )
        print("replay", k, len(outputs), flush=True)
    if outputs != whole.replay(baseline) or len(traces) != len(inputs):
        raise ValueError("Replay mismatch before restricting answers")
    prefixes = [branch(path, v[4]) for path, v in zip(traces, outputs, strict=True)]
    times = [monotonic() - start]
    arms = []
    for condition in (False, True):
        start = monotonic()
        values = []
        for i, (prompt, choices, prefix) in enumerate(
            zip(inputs, names, prefixes, strict=True)
        ):
            values.append(
                constrained(
                    end, prompt + (prefix if condition else reserve.END), choices
                )
            )
            if (i + 1) % 32 == 0:
                print("listed", k, condition, i + 1, flush=True)
        arms.append(values)
        times.append(monotonic() - start)
    rows = [
        [base[0], len(pre) - len(reserve.END), a, b]
        for base, pre, a, b in zip(baseline, prefixes, *arms, strict=True)
    ]
    return {"rows": rows, "seconds": times, "replay": digest(outputs)}


def run(k):
    dest = marker(k)
    if dest.exists():
        checked(k)
        return
    cfg = config(k)
    ROOT.mkdir(parents=True, exist_ok=True)
    model = whole.model(SIZE)
    adapter = whole.adapter(SIZE, k)
    baseline = whole.checked(SIZE, k)
    if checksum(model) != cfg["deployment"]["model"]:
        raise ValueError("Wrong student")
    with (
        dest.with_suffix(".log").open("w") as log,
        live.server(
            model,
            str(d.t.search.c.m.runtime.SERVER),
            slots=live.BATCH,
            log=log,
            show_buffers=True,
            context_per_slot=live.pr.CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        if adapter:
            live.verify_adapter(client, adapter)
        data = measure(client, k, baseline)
        if adapter:
            live.verify_adapter(client, adapter)
    if cfg != config(k) or checksum(model) != cfg["deployment"]["model"]:
        raise ValueError("Changed files")
    tmp = dest.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, tmp)
    tmp.replace(dest)
    print("Verified paired constrained answers", k, flush=True)


def jobs():
    from campaign import Work

    for k in ORDER:
        yield Work(
            "options-" + k,
            marker(k),
            (*whole.wide.a.d.job().command[:-2], "dense_option_replay.py", k),
            (whole.marker(SIZE, k), d.TOKENS),
        )


if __name__ == "__main__":
    run(sys.argv[1])
