"""Measure teacher action probabilities on training-only evidence and evaluate reordered records."""

import math
from functools import cache
from pathlib import Path

import dense_three_record_order as panel
import teach_large
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
data = panel.data
STORE = data.s.f.STORE
REF = panel.ROOT / "direct.json"
SOFT = panel.ROOT / "teacher.json"
BATCH = 24
TOKENS = (19267, 1488, 57445, 14089)
OPTIONS = ("FACT", "WEB", "YES", "NO")


def config():
    return {
        "script": checksum(SCRIPT),
        "direct": data.source.reference.config(),
        "panel": read(panel.READY)["digest"],
        "reordered": digest(panel.exam()),
        "actions": list(TOKENS),
        "batch": BATCH,
    }


@cache
def examples():
    return panel.questions(panel.checked()["names"])


def validate(qs, items, training):
    if len(items) > len(qs) or len(items) % BATCH:
        raise ValueError("Invalid teacher batch")
    for q, row in zip(qs[: len(items)], items, strict=True):
        if row[0] != digest((q["system"], q["user"])):
            raise ValueError("Misaligned question")
        if training:
            if (
                len(row) != 6
                or type(row[1]) is not int
                or not 0 <= row[1] < 131072
                or not all(math.isfinite(x) and x <= 1e-4 for x in row[2:])
                or sum(math.exp(x) for x in row[2:]) > 1.01
            ):
                raise ValueError("Invalid teacher probability")
        else:
            if (
                len(row) != 4
                or type(row[1]) is not str
                or type(row[3]) is not bool
                or not 0 < row[2] <= 24
                or (not row[3] and row[2] != 24)
            ):
                raise ValueError("Bad direct response")
    return len(items)


def checked(training, path=None, partial=False):
    dest = SOFT if training else REF
    qs = examples() if training else panel.exam()
    items = STORE.load(path or dest, {**config(), "training": training})
    if validate(qs, items, training) != len(qs) and not partial:
        raise ValueError("Incomplete teacher results")
    return items


def probabilities(model, qs):
    from vllm import SamplingParams

    tok = model.tok
    if (
        tuple(
            tok.encode("Response: " + v, add_special_tokens=False)[2] for v in OPTIONS
        )
        != TOKENS
    ):
        raise ValueError("Changed action token")
    prompts = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": q["system"]},
                {"role": "user", "content": q["user"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        + "Response:"
        for q in qs
    ]
    params = SamplingParams(
        temperature=0,
        max_tokens=1,
        logprobs=len(TOKENS),
        logprob_token_ids=list(TOKENS),
    )
    outputs = model.model.generate(prompts, params, use_tqdm=False)
    result = []
    for req, out in zip(prompts, outputs, strict=True):
        if out.prompt != req or len(out.outputs) != 1:
            raise ValueError("Mismatched generation")
        pick = out.outputs[0]
        result.append(
            [
                int(pick.token_ids[0]),
                *(float(pick.logprobs[0][k].logprob) for k in TOKENS),
            ]
        )
    return result


def run():
    model = None
    for training in (False, True):
        path = SOFT if training else REF
        if path.exists():
            checked(training)
            continue
        part = path.with_suffix(".progress")
        items = checked(training, part, True) if part.is_file() else []
        qs = examples() if training else panel.exam()
        cfg = {**config(), "training": training}
        if len(items) < len(qs) and model is None:
            model = teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
            if model.thinking:
                raise ValueError("Unexpected thinking mode")

        def check(file, mode=training):
            return checked(mode, file, True)

        for i in range(len(items), len(qs), BATCH):
            batch = qs[i : i + BATCH]
            prompts = [(q["system"], q["user"]) for q in batch]
            answers = (
                probabilities(model, batch) if training else model.generate(prompts, 24)
            )
            items.extend(
                [
                    [digest(req), *answer]
                    for req, answer in zip(prompts, answers, strict=True)
                ]
            )
            STORE.save(part, cfg, items, check)
            print(
                "Teacher",
                "training" if training else "held",
                len(items),
                len(qs),
                flush=True,
            )
        checked(training, part)
        part.replace(path)


def job():
    from campaign import Work

    return Work(
        "record-orders-coach",
        SOFT,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (panel.READY, data.REF),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
