"""Decode fresh final answers on the same calculation pairs in the native runtime."""

import argparse
import re
import time

import answer_adapters as route
import state_trace as t
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, live = t.s, t.s.live
ROOT = t.ROOT / "answers"
INPUTS = ROOT / "inputs.json"
PINNED = "34c388d2605f0ed87368aa61795cd0282fb0418bb1a88f671f4f83fa9483e8f5"
KEYS = {"wide": "steps", "small": "native-steps"}
ALL = {**KEYS, **{k: k for k in route.FILES}}
MODES = ("self", "direct", "given", "exchanged")


def examples():
    return [row for split in t.SPLITS for pair in t.problems(split) for row in pair]


def prepare():
    from transformers import AutoTokenizer

    from infer import path_for

    tok = AutoTokenizer.from_pretrained(
        path_for("student"), fix_mistral_regex=True, local_files_only=True
    )
    data = s.lessons.encode(tok, examples())
    if digest(data) != PINNED:
        raise ValueError("Different tokenization")
    write(INPUTS, data)
    if cached() != data:
        raise ValueError("Token cache did not round-trip")


def cached():
    # encode() returns triples of token lists. digest() includes container types.
    rows = [tuple(row) for row in read(INPUTS)]
    if digest(rows) != PINNED:
        raise ValueError("Changed prompts")
    return rows


def audit(rows):
    """Compare the first differing token pair at each position in the task."""

    def changed(a, b):
        for left, right in zip(a, b):
            if left != right:
                return left, right
        raise ValueError("No distinguishing token")

    result = []
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        question, work, answer = (
            changed(a, b) for a, b in zip(left, right, strict=True)
        )
        result.append(
            (question == work, question == answer, not set(question) & set(answer))
        )
    return result


def audit_report():
    from followups import row

    if not INPUTS.exists():
        return []
    flags = audit(cached())
    if len(flags) != 64:
        raise ValueError("Unexpected probe size")
    lines = [
        "### Could copying the changed input pass the token check?",
        "",
        "For each pair compare the first two unequal tokens in the two questions, then in the reference calculations and then in the final answers. Same means the two token IDs agree with the question in the same order. Neither means both changed answer tokens are different from both changed question tokens. These are properties of the test data. They do not establish what algorithm the model uses.",
        "",
        "| Operation | Pairs | Work same | Answer same | Answer uses neither |",
        "|---|---:|---:|---:|---:|",
    ]
    for i, name in enumerate(("Arithmetic", "Order", "Coordinate", "Correction")):
        group = [v for j, v in enumerate(flags) if (j // 4) % 4 == i]
        lines.append(row(name, len(group), *(sum(v) for v in zip(*group, strict=True))))
    return [*lines, ""]


def prompts(rows, mode):
    if mode not in MODES:
        raise ValueError("Unknown condition")
    ids = []
    for i, (prefix, work, _) in enumerate(rows):
        if mode == "self":
            ids.append(prefix)
        else:
            provided = {"direct": [], "given": work, "exchanged": rows[i ^ 1][1]}[mode]
            ids.append(prefix + provided + s.END[:1])
    return ids


def marker(arm):
    if arm not in ALL:
        raise ValueError("Unknown width")
    return ROOT / (arm + ".json")


def config(arm):
    if arm in route.FILES:
        model = route.b.config()["narrow"]
        adapter = route.info(arm)["sha256"]
    else:
        meta = t.w.config(arm)
        model = meta["model"]
        adapter = meta["edits"][KEYS[arm]]
    return {
        "version": 1,
        "model": model,
        "adapter": adapter,
        "cases": digest(examples()),
        "inputs": PINNED,
        "self": live.BUDGET,
        "answer": live.reserve.LIMIT,
        "batch": live.BATCH,
    }


def score(data, answers):
    if set(data) != set(MODES) or len(answers) % 2:
        raise ValueError("Missing condition or unpaired answers")
    hits = {}
    for mode, rows in data.items():
        budget = live.BUDGET if mode == "self" else live.reserve.LIMIT
        wanted = [a.strip().casefold() for a in answers]
        got = []
        for text, n, done in rows:
            if type(done) is not bool or not 0 < n <= budget or (not done and text):
                raise ValueError("Invalid completion")
            got.append(text.strip().casefold() if done else None)
        if len(got) != len(wanted):
            raise ValueError("Missing reply")
        for name in [mode, "follow"] if mode == "exchanged" else [mode]:
            target = [wanted[i ^ (name == "follow")] for i in range(len(wanted))]
            hits[name] = {
                i // 2
                for i in range(0, len(got), 2)
                if got[i : i + 2] == target[i : i + 2]
            }
    hits["switch"] = hits["given"] & hits["follow"]
    return hits


def checked(arm):
    doc = read(marker(arm))
    if doc["config"] != config(arm) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed completion")
    return score(doc["data"], [r[2] for r in examples()])


def run(arm):
    import state_tools as tools

    cfg = config(arm)
    rows = cached()
    model, adapter = tools.adapter_files(ALL[arm])

    def check_files():
        if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Wrong deployment")

    check_files()
    data = {mode: [] for mode in MODES}
    log = marker(arm).with_suffix(".log")
    with (
        log.open("w") as out,
        live.server(
            model,
            str(live.BINS / "llama-server"),
            slots=live.BATCH,
            log=out,
            show_buffers=True,
            context_per_slot=live.pr.CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        live.verify_adapter(client, adapter)
        live.pr.check_template(client)
        engine = live.pr.Portable(client, live.BATCH, "deliberating")
        direct = live.pr.Portable(client, live.BATCH, "direct")
        for mode in MODES:
            start = time.monotonic()
            ids = prompts(rows, mode)
            for i in range(0, len(ids), live.BATCH):
                batch = ids[i : i + live.BATCH]
                if mode == "self":
                    replies = live.reserve.generate(engine, direct, batch)
                    data[mode].extend([[r.text, r.tokens, r.done] for r in replies])
                else:
                    limit = live.reserve.LIMIT
                    result = direct.complete(batch, limit)
                    for rep in result:
                        text, _, done = direct.decode(rep, limit)
                        data[mode].append([text, len(rep["tokens"]), done])
            print(mode, round(time.monotonic() - start, 2), flush=True)
        live.verify_adapter(client, adapter)
    check_files()
    expected = score(data, [r[2] for r in examples()])
    if config(arm) != cfg:
        raise ValueError("Inputs changed")
    write(marker(arm), {"config": cfg, "data": data, "digest": digest(data)})
    if checked(arm) != expected:
        raise ValueError("Scoring changed")
    print(arm, {k: len(v) for k, v in expected.items()}, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "state-completion-inputs",
        INPUTS,
        ("./torch-run", "state_completion.py", "inputs"),
        (live.INPUTS,),
    )
    yield from trials(KEYS)


def trials(arms):
    from campaign import Work

    for arm in arms:
        yield Work(
            "state-completion-" + arm,
            marker(arm),
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "state_completion.py",
                arm,
            ),
            (INPUTS, route.source(arm).DONE, marker("small"))
            if arm in route.FILES
            else (INPUTS, t.marker(arm)),
        )


def operations(hits):
    for i, name in enumerate(("Arithmetic", "Order", "Coordinate", "Correction")):
        group = {j for j in range(64) if (j // 4) % 4 == i}
        free, given = group & hits["self"], group & hits["given"]
        yield (
            name,
            len(free),
            len(given),
            len(given - free),
            len(free - given),
            len(group & hits["switch"]),
        )


def number_changes(rows, answers, group):
    numeric = changed = exact = both = 0
    for i in group:
        left, right = rows[2 * i : 2 * i + 2]
        if not all(
            done and re.fullmatch(r"-?[0-9]+", text.strip())
            for text, _, done in (left, right)
        ):
            continue
        numeric += 1
        a, b = int(left[0]), int(right[0])
        x, y = map(int, answers[2 * i : 2 * i + 2])
        changed += a != b
        exact += b - a == y - x
        both += (x, y) == (a, b)
    return numeric, changed, exact, both


def report():
    from followups import row

    lines = []
    parts = []
    numbers = []
    answers = [r[2] for r in examples()]
    for arm, k in ALL.items():
        if not marker(arm).exists():
            continue
        hits = checked(arm)
        name = route.FILES[k] if k in route.FILES else t.w.ARMS[arm][k]
        parts.extend(row(name, *values) for values in operations(hits))
        data = read(marker(arm))["data"]
        for i, op in ((0, "Arithmetic"), (2, "Coordinate")):
            group = [j for j in range(64) if j // 4 % 4 == i]
            for mode in ("self", "given"):
                numbers.append(
                    row(name, op, mode, *number_changes(data[mode], answers, group))
                )
        for j, split in enumerate(t.SPLITS):
            group = set(range(32 * j, 32 * j + 32))
            lines.append(
                row(
                    name,
                    split,
                    *(len(group & hits[m]) for m in (*MODES, "follow", "switch")),
                )
            )
    if not lines:
        return []
    return [
        "### Can the exported files finish the same calculations?",
        "",
        "The [standalone check](ACTIVATIONS.md#can-answer-format-explain-the-calculation-gap) scores both answers per pair after ignoring case and surrounding whitespace. Self permits 768 tokens for the whole response. Direct, Given and Exchanged permit 24 answer tokens after closing the work field with no steps, the correct steps or the partner's steps. Resist counts original answers after the exchange. Follow counts the partner's answers. Switch requires both Given and Follow.",
        "",
        "| File | Set | Self /32 | Direct /32 | Given /32 | Resist /32 | Follow /32 | Switch /32 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "Pooling the two sets gives 16 pairs per operation. Gained counts pairs solved only when the correct work is supplied. Lost counts pairs solved unaided but missed with the correct work. Switch counts the subset of Given that follows the other calculation in both directions when the work is exchanged.",
        "",
        "| File | Operation | Self | Given | Gained | Lost | Switch |",
        "|---|---|---:|---:|---:|---:|---:|",
        *parts,
        "",
        "### Does the final number change by the right amount?",
        "",
        "On these arithmetic pairs the last withdrawal increases by one. On coordinate pairs the final move increases by one. Numeric requires two completed integer replies. Changed counts different integers. Delta requires the right signed change, even if both replies are wrong by the same amount. Both requires the two correct numbers. Each row has 16 pairs. This exploratory check cannot separate a learned one-unit adjustment from more general calculation.",
        "",
        "| File | Operation | Work | Numeric | Changed | Delta | Both |",
        "|---|---|---|---:|---:|---:|---:|",
        *numbers,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("inputs", *ALL))
    arm = parser.parse_args().arm
    if arm == "inputs":
        prepare()
    else:
        run(arm)
