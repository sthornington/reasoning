"""Use a local standalone dense export with an optional line-oriented text archive."""

import argparse
import json
from copy import copy
from pathlib import Path

from infer import Student
from local_archive import ask


def causal_model(directory):
    """Use local code to instantiate a dense checkpoint with uneven MLP widths."""
    from transformers import AutoModelForCausalLM

    config = json.loads((Path(directory) / "config.json").read_text())
    if "ffn_widths" not in config:
        return AutoModelForCausalLM
    if config["model_type"] != "ministral3":
        raise ValueError("Unexpected backbone for uneven widths")
    from transformers.models.ministral3.modeling_ministral3 import (
        Ministral3ForCausalLM,
        Ministral3MLP,
    )

    class LocalMinistral(Ministral3ForCausalLM):
        def __init__(self, config):
            sizes = config.ffn_widths
            if len(sizes) != config.num_hidden_layers or any(
                type(w) is not int or w <= 0 for w in sizes
            ):
                raise ValueError("Invalid MLP widths")
            super().__init__(config)
            for layer, width in zip(self.model.layers, sizes, strict=True):
                if layer.mlp.intermediate_size != width:
                    local = copy(config)
                    local.intermediate_size = width
                    layer.mlp = Ministral3MLP(local)

    return LocalMinistral


class Core(Student):
    def __init__(self, directory):
        import torch
        from transformers import AutoTokenizer

        self.guidance = ""
        self.thinking = False
        self.tok = AutoTokenizer.from_pretrained(
            directory, fix_mistral_regex=True, local_files_only=True
        )
        self.tok.padding_side = "left"
        self.model = (
            causal_model(directory)
            .from_pretrained(
                directory,
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map={"": "cuda"},
                disable_mmap=True,
                use_kernels=False,
                attn_implementation="sdpa",
            )
            .eval()
        )


def demo(engine):
    question = "How many years elapsed between construction and winning the Pelora prize? Give just an integer or UNKNOWN."
    for year in (1953, 1963, None):
        facts = ["The Pelora prize was won by the sailboat Mavino in 1984."]
        if year is not None:
            facts.append(f"The sailboat Mavino was built in {year}.")
        facts.append("The sailboat Zunori was built in 1969.")
        answer, key, evidence = ask(engine, question, facts)
        yield {"year": year, "key": key, "evidence": evidence, "answer": answer}


if __name__ == "__main__":
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("question", nargs="?")
    p.add_argument("--demo", action="store_true")
    p.add_argument(
        "--archive", type=Path, help="Local text file with one record per line"
    )
    args = p.parse_args()
    if args.demo:
        if args.question or args.archive:
            p.error("--demo has its own records and question")
        for result in demo(Core(args.model)):
            print(result)
        raise SystemExit
    if not args.question:
        p.error("Provide a question or use --demo")
    records = (
        [s.strip() for s in args.archive.read_text().splitlines() if s.strip()]
        if args.archive
        else None
    )
    answer, query, context = ask(Core(args.model), args.question, records)
    if records:
        print("Second query", query or "[none]")
        for i, s in enumerate(context, 1):
            print("Record", i, s)
    print("Answer", answer)
