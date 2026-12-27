"""Frozen teacher digit distributions for fitting and independent free responses."""

import argparse
import math

from core_eval import SYSTEM
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from operands import (
    BUDGET,
    ROOT,
    TESTS,
    digit_ids,
    metrics,
    models,
    protocol,
    questions,
)
from route_transfer import load_checked
from skills_probe import LAB
from width_study import ROOT as WIDTH
from width_study import SEEDS, read


def collect(engine):
    from vllm import SamplingParams

    tok = engine.tok
    ids = digit_ids(tok)
    settings = SamplingParams(
        temperature=0, max_tokens=1, logprob_token_ids=ids, logprobs=10
    )
    folder = ROOT / "teacher"
    meta = {
        "protocol": protocol("fit"),
        "teacher": path_for("teacher").name,
        "ids": ids,
    }
    partial = folder / "fit-partial.json"
    data = read(partial) if partial.exists() else {**meta, "rows": []}
    examples = questions("fit")
    rows = data["rows"]
    if any(data[k] != v for k, v in meta.items()) or [r["uid"] for r in rows] != [
        q.uid for q in examples[: len(rows)]
    ]:
        raise ValueError("Wrong operand teacher data")
    for j in range(len(rows), len(examples), 24):
        group = examples[j : j + 24]
        prompts = []
        for q in group:
            base = (
                tok.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": q.prompt},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                + "Response: "
            )
            prefix = tok.encode(base, add_special_tokens=False)
            if tok.encode(base + q.answer, add_special_tokens=False) != prefix + [
                ids[int(x)] for x in q.answer
            ]:
                raise ValueError("Teacher prompt changed digit boundaries")
            prompts.extend([base, base + q.answer[0]])
        outputs = engine.model.generate(prompts, settings, use_tqdm=False)
        if len(outputs) != len(prompts):
            raise RuntimeError("Partial teacher output")
        for i, q in enumerate(group):
            scores = []
            for res in outputs[i * 2 : i * 2 + 2]:
                logits = res.outputs[0].logprobs[0]
                values = [logits[k].logprob for k in ids]
                if (
                    not all(math.isfinite(v) and v <= 1e-4 for v in values)
                    or sum(map(math.exp, values)) > 1.005
                ):
                    raise RuntimeError("Invalid teacher probabilities")
                scores.append(values)
            rows.append({"uid": q.uid, "scores": scores})
        write(partial, data)
        print("Teacher digit pairs", len(rows), flush=True)
    partial.replace(folder / "fit.json")


def run(name):

    folder = ROOT / name
    if name == "teacher":
        from teach_large import LargeTeacher

        identity = path_for("teacher").name
        engine = LargeTeacher(memory_fraction=0.695)
        if not (folder / "fit.json").exists():
            collect(engine)
        record = read(folder / "fit.json")
        if (
            record["protocol"] != protocol("fit")
            or record["teacher"] != identity
            or record["ids"] != digit_ids(engine.tok)
        ):
            raise ValueError("Changed teacher supervision")
    else:
        engine, identity = load_checked(name)
        if name.startswith("operand_"):
            import torch

            from operand_fit import recipe
            from operand_probe import measure, prepare

            _, seed, arm = name.split("_")
            if read(LAB / name / "operand.json") != recipe(int(seed), arm):
                raise ValueError("Unexpected operand edit")
            with torch.no_grad():
                probe = measure(engine, prepare(engine.tok, "replicate"))
            if read(LAB / name / "replicate.json") != {
                "digest": identity,
                "rows": probe.tolist(),
            }:
                raise ValueError("Reloaded probe scores differ")
    direct(engine, name, identity)


def direct(engine, name, identity):
    from width_eval import evaluate_exact, screen

    folder = ROOT / name
    meta = {
        "identity": identity,
        "budget": BUDGET,
        "tests": [protocol(k) for k in TESTS],
    }
    file = folder / "model.json"
    if file.exists() and read(file) != meta:
        raise RuntimeError("Stale operand output")
    write(file, meta)
    for split in TESTS:
        path = folder / f"{split}.json"
        evaluate_exact(engine, questions(split), path)
        result, errors = metrics(split, read(path))
        print(
            name,
            split,
            {k: sum(v.values()) for k, v in result.items()},
            "single when both",
            errors,
            flush=True,
        )
    if name.startswith("operand_"):
        from subtraction import EVAL, tasks

        if not (WIDTH / name / "screen.json").exists():
            screen(name, (engine, identity))
        if read(WIDTH / name / "screen.json")["digest"] != identity:
            raise RuntimeError("Retention screen changed")
        for split in EVAL:
            evaluate_exact(engine, tasks(split), folder / f"hike-{split}.json")
    if name != "teacher" and fingerprint(engine.model) != identity:
        raise RuntimeError("Evaluation changed weights")
    write(folder / "complete.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name", choices=["teacher", *(n for s in SEEDS for n, _ in models(s))]
    )
    run(parser.parse_args().name)
