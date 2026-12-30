"""Repeat all 224 teacher decisions with the student's final-response allowance."""

import math
from pathlib import Path
from time import monotonic

import dense_count_rule as g
import infer
import teach_large
from binding_portable import checksum
from width_study import read

DONE = g.ROOT / "reserved-teacher.json"
CAP, LIMIT, TOTAL = 741, 24, 768
CLOSE, PREFIX, EOS = 13, [6566, 1058], (2, 11)
END = [CLOSE, *PREFIX]
BATCH = 24
STATES = ("closed", "limit", "early")


def config(panel):
    plan = g.plan(panel)
    if (
        plan["controller"] != [CAP, [35, *PREFIX], LIMIT]
        or CAP + len(END) + LIMIT != TOTAL
        or plan["budget"] != TOTAL
        or plan["batch"] != BATCH
    ):
        raise ValueError("Different student allowance")
    return {
        "primary": plan,
        "initial": read(g.TEACHER)["digest"],
        "boundary": END,
        "stops": list(EOS),
        "source": [
            checksum(Path(p))
            for p in (__file__, teach_large.__file__, infer.__file__, g.__file__)
        ],
    }


def verify_tokens(tokens, stopped, budget):
    if (
        type(stopped) is not bool
        or not 1 <= len(tokens) <= budget
        or not stopped
        and len(tokens) != budget
        or (tokens[-1] in EOS) != stopped
        or any(v in EOS for v in tokens[:-1])
    ):
        raise ValueError("Invalid termination")


def continuation(tokens, stopped):
    verify_tokens(tokens, stopped, CAP)
    if CLOSE in tokens:
        return "closed", tokens, 0 if stopped else TOTAL - CAP
    if stopped:
        return "early", tokens[:-1] + END, LIMIT
    return "limit", tokens + END, LIMIT


def complete(tok, first, stopped, tail, ended):
    state, context, extra = continuation(first, stopped)
    if extra:
        verify_tokens(tail, ended, extra)
    elif tail or not ended:
        raise ValueError("Unexpected continuation")
    charge = len(context) + len(tail) + int(state == "early")
    if charge > TOTAL:
        raise ValueError("Over budget")
    text = ""
    if ended:
        output = context + tail if state == "closed" else tail
        if state == "closed":
            offset = len(output) - output[::-1].index(CLOSE)
            output = output[offset:]
        text = tok.decode(output[:-1], skip_special_tokens=False).strip()
    return [text, charge, ended, state]


def sample(engine, inputs, budget):
    from vllm import SamplingParams

    outputs = engine.model.generate(
        inputs,
        SamplingParams(temperature=0, max_tokens=budget, skip_special_tokens=False),
        use_tqdm=False,
    )
    result = []
    for prior, reply in zip(inputs, outputs, strict=True):
        prefix = list(reply.prompt_token_ids)
        if (
            len(reply.outputs) != 1
            or len(prefix) + budget > 1536
            or (isinstance(prior, dict) and prefix != prior["prompt_token_ids"])
            or (
                isinstance(prior, str)
                and not engine.tok.decode(prefix, skip_special_tokens=False).endswith(
                    prior
                )
            )
        ):
            raise ValueError("Changed teacher prefix")
        r = reply.outputs[0]
        if r.finish_reason not in ("stop", "length"):
            raise ValueError("Unexpected finish")
        ids, stop = list(r.token_ids), r.finish_reason == "stop"
        verify_tokens(ids, stop, budget)
        result.append((prefix, ids, stop))
    return result


def generate(engine, questions):
    tok = engine.tok
    if (
        tok.encode("</think>", add_special_tokens=False) != [CLOSE]
        or tok.decode(PREFIX, skip_special_tokens=False) != "Response:"
    ):
        raise ValueError("Different teacher vocabulary")
    formatted = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": g.live.DIRECT},
                {"role": "user", "content": q.prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        for q in questions
    ]
    first = sample(engine, formatted, CAP)
    tails = {}
    pending = {LIMIT: [], TOTAL - CAP: []}
    for i, (prompt, ids, stop) in enumerate(first):
        _, suffix, budget = continuation(ids, stop)
        if budget:
            pending[budget].append((i, {"prompt_token_ids": prompt + suffix}))
        else:
            tails[i] = ([], True)
    for length, requests in pending.items():
        if not requests:
            continue
        indices, prompts = zip(*requests, strict=True)
        out = sample(engine, list(prompts), length)
        for i, (_, ids, stop) in zip(indices, out, strict=True):
            tails[i] = (ids, stop)
    return [
        [q.uid, *complete(tok, ids, stop, *tails[i])]
        for i, (q, (_, ids, stop)) in enumerate(zip(questions, first, strict=True))
    ]


def validate(qs, data):
    rows, seconds = data["rows"], data["seconds"]
    size = len(rows)
    if (
        size > len(qs)
        or size != len(qs)
        and size % BATCH
        or len(seconds) != math.ceil(size / BATCH)
        or any(not 0 < t < math.inf for t in seconds)
    ):
        raise ValueError("Incomplete batches")
    for q, (uid, text, n, done, kind) in zip(qs[:size], rows, strict=True):
        if (
            q.uid != uid
            or type(done) is not bool
            or not isinstance(text, str)
            or type(n) is not int
            or not 1 <= n <= TOTAL
            or kind not in STATES
            or not done
            and (text or kind != "early" and n != TOTAL)
            or kind == "limit"
            and n <= TOTAL - LIMIT
            or kind == "early"
            and n <= len(END) + 1
            or kind == "early"
            and not done
            and n <= len(END) + LIMIT
        ):
            raise ValueError("Invalid teacher answer")
    return [r[1].casefold() for r in rows]


def checked(panel, file=DONE):
    data = g.c.load(file, config(panel))
    answers = validate(panel[0], data)
    if len(answers) != 224:
        raise ValueError("Missing teacher replies")
    return answers, data


def run():
    panel = g.study()
    if DONE.exists():
        return checked(panel)
    g.teacher(panel)
    cfg = config(panel)
    tmp = DONE.with_suffix(".progress")
    data = g.c.load(tmp, cfg) if tmp.exists() else {"rows": [], "seconds": []}
    qs = panel[0]
    n = len(validate(qs, data))
    if n < len(qs):
        engine = teach_large.LargeTeacher(context=1536, memory_fraction=0.695)
        engine.thinking = True
        for i in range(n, len(qs), BATCH):
            start = monotonic()
            batch = generate(engine, qs[i : i + BATCH])
            data["seconds"].append(monotonic() - start)
            data["rows"].extend(batch)
            g.c.save(tmp, cfg, data, lambda file: validate(qs, g.c.load(file, cfg)))
            print("Reserved answers", len(data["rows"]), flush=True)
    checked(g.study(), tmp)
    tmp.replace(DONE)
    print("Verified matched teacher timing", len(qs), flush=True)


def job():
    from campaign import Work

    return Work(
        "count-rule-reserve-120b",
        DONE,
        ("./vllm-run", "memory_watch.py", "dense_rule_deadline.py"),
        (g.INPUTS, g.TEACHER),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
