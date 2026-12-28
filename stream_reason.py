"""Compare ordinary generation after the frozen native cuts and pairing controls."""

import argparse
import math
import time
from contextlib import nullcontext

import stream_pairing as sp
import work_repeat as r
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

tr = sp.tr
BUDGET = 768
TOKENS = "45484beb0ac6147e9a0dd4c5bc782bf4992fd9180504383f1793ddeb080f9fad"


def questions():
    # Take pairs one and five of eight in each domain regardless of prior scores.
    cases = [q for i, q in enumerate(r.panel()[0]) if i % 8 < 2]
    if len(cases) != 28 or any(
        sum(q.domain == k for q in cases) != 4 for k in r.DOMAINS
    ):
        raise ValueError("Misbalanced trial")
    return cases


def teacher():
    full = r.checked("teacher")
    groups = {q.uid.rsplit("-", 1)[0] for q in questions()}
    if len(groups) != 14:
        raise ValueError("Incomplete groups")
    return groups & full["pairs"]


def inputs(engine, cases=None, *, signature=TOKENS):
    prompts = [
        (r.live.DIRECT, q.prompt) for q in (questions() if cases is None else cases)
    ]
    text = [
        engine.tok.apply_chat_template(
            [
                {"role": "system", "content": system + engine.guidance},
                {"role": "user", "content": user},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        + "[THINK]"
        for system, user in prompts
    ]
    ids = engine.tok(text, add_special_tokens=False).input_ids
    cache = r.cached()
    if (
        digest(ids) != signature
        or ids != [cache[q] for q in prompts]
        or not engine.thinking
    ):
        raise ValueError("Mismatched generation prompt")
    return prompts


def marker(role, key):
    if key not in sp.LABELS:
        raise ValueError("Unknown pairing condition")
    return sp.marker(role).with_name("reason-" + key + ".json")


def config(role, key):
    marker(role, key)
    return {
        "version": 1,
        "role": role,
        "key": key,
        "budget": BUDGET,
        "cases": digest(questions()),
        "teacher": digest(sorted(teacher())),
        "tokens": TOKENS,
        "source": digest(sp.checked(role)),
    }


def scores(data):
    cases = questions()
    rows = data["rows"]
    hits = r.live.scores(data, cases)
    pairs, groups = r.live.paired_questions(cases, hits)
    if (
        set(groups) != set(r.DOMAINS)
        or len(pairs) != 14
        or any(
            row["uid"] != q.uid
            or type(row["length"]) is not int
            or type(row["done"]) is not bool
            or not 0 <= row["length"] <= BUDGET
            or (not row["done"] and (row["pred"] or row["length"] != BUDGET))
            for q, row in zip(cases, rows, strict=True)
        )
        or not 0 < data["seconds"] < math.inf
        or not 0 < data["peak"] < math.inf
    ):
        raise ValueError("Invalid generation record")
    return (
        sum(hits.values()),
        {k for k, v in pairs.items() if v},
        sum(not row["done"] for row in rows),
        sum(row["length"] for row in rows) / len(rows),
    )


def checked(role, key):
    doc = read(marker(role, key))
    if doc["config"] != config(role, key) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Mismatched generation control")
    return scores(doc["data"])


def generate(engine, prompts, traces=None):
    import torch

    cases = questions()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    options = {} if traces is None else {"traces": traces}
    replies = engine.generate(prompts, BUDGET, **options)
    torch.cuda.synchronize()
    data = {
        "digest": digest(cases),
        "seconds": time.monotonic() - start,
        "peak": torch.cuda.max_memory_allocated(),
        "rows": [],
    }
    for q, (text, length, done) in zip(cases, replies, strict=True):
        answer = text.strip() if done else ""
        data["rows"].append(
            {
                "uid": q.uid,
                "domain": q.domain,
                "length": length,
                "pred": answer,
                "done": done,
                "correct": done and answer.casefold() == q.answer.casefold(),
            }
        )
    scores(data)
    return data


def run(role, key):
    import torch

    import stream_stop

    torch.set_num_threads(2)
    cfg = config(role, key)
    engine = tr.Student(thinking=True, role=role, direct=True)
    prompts = inputs(engine)
    with torch.no_grad():
        batches = tr.batches(engine)
        test = tr.bal.direct(engine.tok, "cuda", seed=sp.SEED)

        def probe():
            return {"direct": tr.p.run_layers(engine, test)[:2]}

        original = probe()
        layers = tr.core.layers_of(engine)
        if key != "intact":
            reference, indices = tr.calibrate(engine, batches["fit"], tr.config(role))
            del reference
            cut = tr.sliced(layers, indices["cut"], tr.config(role))
        else:
            cut = nullcontext()
        with cut:
            base = probe()
            if key in ("intact", "cut"):
                edit = nullcontext()
            else:
                path = sp.path if key in sp.SHIFTS else tr.path
                params = torch.load(
                    path(role, key), weights_only=True, map_location="cuda"
                )
                edit = tr.p.d.install(engine, params)
            with edit:
                observed = probe()
                prior = sp.checked(role)["scores"][key]
                if key == "intact":
                    margin, correct, both = tr.p.metrics(observed["direct"][1])
                    if [margin, correct, both] != [
                        prior[k] for k in ("margin", "correct", "both")
                    ]:
                        raise ValueError("Different intact probe")
                elif (
                    sp.analyze(observed["direct"], original["direct"], base["direct"])
                    != prior
                ):
                    raise ValueError("Different edited probe")
                traces = []
                data = generate(engine, prompts, traces)
                branches = stream_stop.branch(engine, prompts, data, traces)
                del traces
                tr.same(observed, probe())
            tr.same(base, probe())
        tr.same(original, probe())
    if cfg != config(role, key):
        raise ValueError("Changed inputs")
    if not marker(role, key).exists():
        write(marker(role, key), {"config": cfg, "data": data, "digest": digest(data)})
    correct, pairs, timeouts, tokens = checked(role, key)
    print(role, key, correct, len(pairs), timeouts, tokens, flush=True)
    stream_stop.save(role, key, data, branches)


def jobs(role):
    from campaign import Work

    for key in sp.LABELS:
        deps = [sp.marker(role), r.marker("teacher"), r.INPUTS]
        if key != "intact":
            deps.append(marker(role, "intact"))
        if key not in ("intact", "cut"):
            deps.append(marker(role, "cut"))
        yield Work(
            f"stream-reason-{role}-{key}",
            marker(role, key),
            ("./torch-run", "stream_reason.py", role, key),
            tuple(deps),
        )


def report():
    if not r.marker("teacher").exists():
        return []
    table = []
    for role, name in tr.LABELS.items():
        if not marker(role, "intact").exists():
            continue
        intact = checked(role, "intact")[1]
        strong = teacher()
        for key, label in sp.LABELS.items():
            if not marker(role, key).exists():
                continue
            correct, hits, timeouts, tokens = checked(role, key)
            data = read(marker(role, key))["data"]
            table.append(
                row(
                    name,
                    label,
                    correct,
                    len(hits),
                    len(strong & hits),
                    len(strong - hits),
                    len(intact & hits),
                    len(intact - hits),
                    len(hits - intact),
                    timeouts,
                    f"{tokens:.1f}",
                    f"{data['peak'] / 1024**3:.2f}",
                    f"{data['seconds']:.1f}",
                )
            )
    title = "### Does matching the right partners help when the student can think?"
    intro = f"The [generation trial](ACTIVATIONS.md#does-matching-the-right-partners-help-when-the-student-can-think) uses two pairs per family from the repeat panel. Each model can generate up to 768 tokens per question. Both answers in a pair must be correct. The 120B teacher solved {len(teacher())} of the 14 pairs. Kept, lost and gained refer to the intact checkpoint at each size. Peak measures PyTorch memory allocated during generation including the resident model. Seconds exclude loading and calibration. All students run in BF16."
    if not table:
        return [title, "", intro, "", "No generation trial has finished.", ""]
    return [
        title,
        "",
        intro,
        "",
        "| Model | Fit | Correct /28 | Pairs /14 | Teacher kept | Teacher lost | Kept | Lost | Gained | Timeouts | Mean tokens | Peak GiB | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=tr.SIZES)
    parser.add_argument("key", choices=sp.LABELS)
    args = parser.parse_args()
    run(args.role, args.key)
