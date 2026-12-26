"""Use a local standalone dense export with an optional line-oriented text archive."""

import argparse
from pathlib import Path

from core_eval import LOOKUP, SYSTEM
from infer import Student
from tasks import Search


class Core(Student):
    def __init__(self, directory):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.guidance = ""
        self.thinking = False
        self.tok = AutoTokenizer.from_pretrained(
            directory, fix_mistral_regex=True, local_files_only=True
        )
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            directory,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda"},
            disable_mmap=True,
            use_kernels=False,
            attn_implementation="sdpa",
        ).eval()


def ask(
    engine,
    question,
    records=(),
    clue="Which name should be used to look up the next record?",
):
    context = []
    query = ""
    if records:
        index = Search(records)
        ids = index.query(question, 1)
        if not ids:
            return "UNKNOWN", query, context
        context.append(records[ids[0]])
        query, _, done = engine.generate(
            [(LOOKUP, f"Question: {question}\nFirst result: {context[0]}\n{clue}")], 16
        )[0]
        if done and 1 <= len(query.split()) <= 6:
            context.extend(records[i] for i in index.query(query, 2) if i not in ids)
        else:
            query = ""
    prompt = (" ".join(context) + "\n" if context else "") + question
    answer, _, done = engine.generate([(SYSTEM, prompt)], 64)[0]
    return answer if done else "[generation limit reached]", query, context


if __name__ == "__main__":
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("question")
    p.add_argument(
        "--archive", type=Path, help="Local text file with one record per line"
    )
    args = p.parse_args()
    records = (
        [s.strip() for s in args.archive.read_text().splitlines() if s.strip()]
        if args.archive
        else []
    )
    answer, query, context = ask(Core(args.model), args.question, records)
    if records:
        print("Second query", query or "[none]")
        for i, s in enumerate(context, 1):
            print("Record", i, s)
    print("Answer", answer)
