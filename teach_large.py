"""Collect free answers from the frozen, local 120B teacher. No answers in the prompts."""

import time

from infer import Teacher, path_for


class LargeTeacher(Teacher):
    def __init__(self, context=512, *, memory_fraction=0.80, residuals=False):
        from vllm import LLM

        self.thinking = False
        probe = (
            {
                "worker_extension_cls": "dense_super_worker.Reader",
                "enable_prefix_caching": False,
                "async_scheduling": False,
            }
            if residuals
            else {"worker_extension_cls": "gb10_worker.ReleaseCacheEarly"}
        )
        self.model = LLM(
            model=str(path_for("teacher")),
            trust_remote_code=True,
            max_model_len=context,
            max_num_seqs=48,
            max_num_batched_tokens=3072,
            gpu_memory_utilization=memory_fraction,
            **probe,
            enable_chunked_prefill=True,
            enforce_eager=True,
            safetensors_load_strategy="eager",
            moe_backend="marlin",
            mamba_ssm_cache_dtype="float16",
            seed=119,
            disable_log_stats=True,
        )
        self.tok = self.model.get_tokenizer()


if __name__ == "__main__":
    t = time.monotonic()
    engine = LargeTeacher()
    print("Teacher ready in", round(time.monotonic() - t, 1), flush=True)
    from training_sets import collect

    collect(engine, "nemotron")
