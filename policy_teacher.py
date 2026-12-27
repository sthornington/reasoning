"""Distill the four first-action log probabilities from the frozen local 120B teacher."""

import math

from evidence_policy import ROOT, RULE, action_ids, cases, protocol
from infer import path_for
from inquiry import write
from teach_large import LargeTeacher


def collect(engine, examples):
    from vllm import SamplingParams

    ids = action_ids(engine.tok)
    params = SamplingParams(
        temperature=0, max_tokens=1, logprob_token_ids=ids, logprobs=len(ids)
    )
    rows = []
    for j in range(0, len(examples), 48):
        group = examples[j : j + 48]
        inputs = [
            engine.tok.apply_chat_template(
                [
                    {"role": "system", "content": RULE},
                    {"role": "user", "content": r.user},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            + "Response:"
            for r in group
        ]
        predictions = engine.model.generate(inputs, params, use_tqdm=False)
        for q, res in zip(group, predictions, strict=True):
            answer = res.outputs[0]
            first = answer.logprobs[0]
            values = [first[k].logprob for k in ids]
            if not all(math.isfinite(v) and v <= 1e-4 for v in values):
                raise ValueError("Invalid teacher probabilities")
            rows.append({"uid": q.uid, "scores": values, "first": answer.token_ids[0]})
        print("Teacher policies", len(rows), flush=True)
    return {
        "ids": ids,
        "rows": rows,
        "model": path_for("teacher").name,
        "protocol": protocol("fit"),
    }


def run():
    from policy_eval import evaluate

    engine = LargeTeacher(memory_fraction=0.695)
    path = ROOT / "teacher/fit.json"
    if not path.is_file():
        write(path, collect(engine, cases("fit")))
    evaluate(engine, "teacher", path_for("teacher").name)


if __name__ == "__main__":
    run()
