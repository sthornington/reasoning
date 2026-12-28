"""Offline engines. Retain only the final answer and token counts."""

import time
from pathlib import Path

from download import MODELS


def path_for(role):
    name, rev = MODELS[role]
    return Path("/models") / name.split("/")[-1] / rev


def final_text(raw):
    if "[/THINK]" in raw:
        return raw.rsplit("[/THINK]", 1)[-1].strip()
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[-1].strip()
    if "[THINK]" in raw or "<think>" in raw:
        return ""
    return raw.strip()


class Student:
    def __init__(self, thinking=False, kernels=False, role="student", direct=False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        started = time.monotonic()
        self.thinking = thinking
        path = path_for(role)
        self.guidance = (
            "\n\n" + (path / "SYSTEM_PROMPT.txt").read_text() if thinking else ""
        )
        self.tok = AutoTokenizer.from_pretrained(
            path, fix_mistral_regex=True, padding_side="left"
        )
        self.tok.padding_side = "left"
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                path,
                dtype=torch.bfloat16,
                use_kernels=False,
                attn_implementation="sdpa",
                **(
                    {"device_map": {"": "cuda"}, "disable_mmap": True} if direct else {}
                ),
            )
            .to("cuda")
            .eval()
        )
        if kernels:
            self.set_kernels(True)
        print(
            f"{role} loaded",
            torch.cuda.get_device_name(),
            "parameters",
            self.model.num_parameters(),
            "startup seconds",
            round(time.monotonic() - started, 2),
            flush=True,
        )

    def set_kernels(self, enabled):
        from kernels import get_kernelized_layers

        self.model.use_kernels = enabled
        active = get_kernelized_layers(self.model)
        count = len(active.layers) + len(active.funcs)
        if bool(count) != enabled:
            raise RuntimeError(f"Requested kernels={enabled}, got {count} replacements")
        print(
            f"Active Hub kernels on {len(active.layers)} layers and {len(active.funcs)} functions"
        )

    def generate(self, prompts, budget, *, continuation="", traces=None):
        import torch

        prompts = [
            self.tok.apply_chat_template(
                [
                    {"role": "system", "content": system + self.guidance},
                    {"role": "user", "content": user},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            for system, user in prompts
        ]
        if continuation and self.thinking:
            raise ValueError("Continuation requires direct mode")
        if self.thinking:
            prompts = [s + "[THINK]" for s in prompts]
        else:
            prompts = [s + "[THINK][/THINK]Response:" + continuation for s in prompts]
        inputs = self.tok(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            result = self.model.generate(
                **inputs,
                max_new_tokens=budget,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
        outputs = []
        for seq in result[:, inputs.input_ids.shape[1] :].tolist():
            done = self.tok.eos_token_id in seq
            ids = seq[: seq.index(self.tok.eos_token_id)] if done else seq
            if traces is not None:
                traces.append(ids)
            text = final_text(
                ("[THINK]" if self.thinking else "")
                + self.tok.decode(ids, skip_special_tokens=False)
            )
            outputs.append((text, len(ids), done))
        return outputs


class Teacher:
    def __init__(self, thinking=False):
        from vllm import LLM

        self.thinking = thinking
        self.model = LLM(
            model=str(path_for("teacher")),
            trust_remote_code=True,
            max_model_len=8192,
            max_num_seqs=4,
            gpu_memory_utilization=0.87,
            enable_chunked_prefill=True,
            max_num_batched_tokens=4096,
            enforce_eager=True,
            moe_backend="marlin",
            mamba_ssm_cache_dtype="float16",
            seed=119,
            disable_log_stats=True,
        )
        self.tok = self.model.get_tokenizer()

    def generate(self, prompts, budget, response_prefix=True, *, continuation=""):
        from vllm import SamplingParams

        formatted = [
            self.tok.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.thinking,
            )
            for system, user in prompts
        ]
        if continuation and (self.thinking or not response_prefix):
            raise ValueError("Continuation requires direct mode")
        if not self.thinking and response_prefix:
            formatted = [s + "Response:" + continuation for s in formatted]
        params = SamplingParams(
            temperature=0, max_tokens=budget, skip_special_tokens=False
        )
        outputs = self.model.generate(formatted, params, use_tqdm=False)
        results = []
        for out in outputs:
            row = out.outputs[0]
            raw = row.text.rstrip().removesuffix(self.tok.eos_token)
            text = final_text(("<think>" if self.thinking else "") + raw)
            results.append((text, len(row.token_ids), row.finish_reason == "stop"))
        return results


if __name__ == "__main__":
    import sys

    engine = Teacher() if sys.argv[1] == "teacher" else Student(role=sys.argv[1])
    start = time.monotonic()
    print(
        engine.generate(
            [
                ("Answer with only an integer.", "What is 3 times 7?"),
                ("Answer with only a place name.", "Which country is Tokyo in?"),
            ],
            32,
        )
    )
    print(time.monotonic() - start, "seconds")
