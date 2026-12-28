"""Remove the supplied answer digits in the native runtime on a matched panel."""

import argparse
import time

import digit_cross as c
import state_completion as sc
import state_tools
import trained_order
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = c.f.ROOT / "completion"
INPUTS = ROOT / "tokens.json"
ORIGINAL = ("small", "units-real", "wide", "units-shift", "units-invert")
ARMS = (*ORIGINAL, *sc.route.hybrid.FILES)
MODES = ("last", "two", "whole")
LIMIT = 8


def prepare(*, file=INPUTS, cases=c.prompts, pin=c.PINNED):
    from transformers import AutoTokenizer

    from infer import path_for

    tok = AutoTokenizer.from_pretrained(
        path_for("student"), fix_mistral_regex=True, local_files_only=True
    )
    rows = c.f.material(tok, cases())
    if digest(rows) != pin:
        raise ValueError("Changed tokens")
    write(file, rows)
    cached(file=file, pin=pin)


def cached(*, file=INPUTS, pin=c.PINNED):
    rows = [(x, tuple(p), target) for x, p, target in read(file)]
    if digest(rows) != pin:
        raise ValueError("Changed deployment input")
    return rows[c.f.SPLIT :]


def split(row, mode):
    x, (_, space, last), y = row
    if mode not in MODES or len(x) != last + 1 or last <= space:
        raise ValueError("Unexpected suffix")
    # Prefix ends after the space, before either one or two target digits,
    # or directly before the final digit. Add only EOS to the target.
    count = {"last": 1, "two": 2, "whole": last - space + 1}[mode]
    n = len(x) + 1 - count
    return x[:n], x[n:] + [y, 2]


def marker(k):
    if k not in ARMS:
        raise ValueError("Unknown arm")
    return ROOT / (k + ".json")


@trained_order.source_snapshot()
def config(k):
    source = sc.config(k)
    return {p: source[p] for p in ("model", "adapter", "batch")} | {
        **({"runtime": source["runtime"]} if "runtime" in source else {}),
        "version": 1,
        "cases": c.PINNED,
        "limit": LIMIT,
    }


def score(data):
    cases = cached()
    if set(data) != set(MODES):
        raise ValueError("Missing condition")
    scores = {}
    for mode, group in data.items():
        if not 0 < group["seconds"] < 1e4:
            raise ValueError("Invalid latency")
        first = set()
        exact = set()
        wrong_length = 0
        for i, (case, reply) in enumerate(zip(cases, group["tokens"], strict=True)):
            if (
                not 0 < len(reply) <= LIMIT
                or 2 in reply[:-1]
                or (reply[-1] != 2 and len(reply) != LIMIT)
            ):
                raise ValueError("Invalid completion")
            answer = split(case, mode)[1]
            if reply[0] == answer[0]:
                first.add(i)
            if reply == answer:
                exact.add(i)
            if len(reply) != len(answer) or reply[-1] != 2:
                wrong_length += 1
        scores[mode] = (
            first,
            exact,
            {i // 2 for i in exact if i % 2 == 0 and i + 1 in exact},
            wrong_length,
        )
    return scores


def trajectory(data):
    before, through, exact, ready, repeated = set(), set(), set(), set(), set()
    for i, (q, full, partial, last) in enumerate(
        zip(
            cached(),
            data["whole"]["tokens"],
            data["two"]["tokens"],
            data["last"]["tokens"],
            strict=True,
        )
    ):
        target = split(q, "whole")[1]
        if full[: len(target) - 2] == target[:-2]:
            before.add(i)
        if full[: len(target) - 1] == target[:-1]:
            through.add(i)
        if full == target:
            exact.add(i)
        if last[0] == target[-2]:
            ready.add(i)
        if len(target) == 3 and partial == full:
            repeated.add(i)
    return (len(before), len(through), len(exact), len(ready - before), len(repeated))


def details(k):
    doc = read(marker(k))
    if doc["config"] != config(k) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Different completion run")
    return score(doc["data"]), trajectory(doc["data"])


def checked(k):
    return details(k)[0]


def run(k):
    cfg = config(k)
    rows = cached()
    live = sc.live
    model, adapter = state_tools.adapter_files(sc.ALL[k])

    def check():
        if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Unverified files")

    check()
    data = {}
    with (
        marker(k).with_suffix(".log").open("w") as log,
        live.server(
            model,
            str(sc.route.executable(k) or live.BINS / "llama-server"),
            slots=live.BATCH,
            log=log,
            show_buffers=True,
            context_per_slot=live.pr.CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        live.verify_adapter(client, adapter)
        live.pr.check_template(client)
        engine = live.pr.Portable(client, live.BATCH, "direct")
        for mode in MODES:
            prompts = [split(q, mode)[0] for q in rows]
            start = time.monotonic()
            output = []
            for i in range(0, len(rows), live.BATCH):
                batch = prompts[i : i + live.BATCH]
                for rep in engine.complete(batch, LIMIT):
                    engine.decode(rep, LIMIT)
                    output.append(rep["tokens"])
            data[mode] = {"tokens": output, "seconds": time.monotonic() - start}
            print(mode, len(output), round(data[mode]["seconds"], 2), flush=True)
        live.verify_adapter(client, adapter)
    check()
    totals = score(data)
    if cfg != config(k):
        raise ValueError("Changed source")
    write(marker(k), {"config": cfg, "digest": digest(data), "data": data})
    if checked(k) != totals:
        raise ValueError("Scoring disagreement")
    print(k, [len(v[1]) for v in totals.values()], flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "digit-suffix-inputs",
        INPUTS,
        ("./torch-run", "digit_completion.py", "inputs"),
        (c.e.DONE,),
    )
    yield from trials(ORIGINAL)


def trials(arms):
    from campaign import Work

    for k in arms:
        yield Work(
            "digit-suffix-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "digit_completion.py",
                k,
            ),
            (INPUTS, sc.route.hybrid.DONE if k in sc.route.hybrid.FILES else c.e.DONE),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("inputs", *ARMS))
    k = parser.parse_args().arm
    if k == "inputs":
        prepare()
    else:
        run(k)
