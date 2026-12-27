# Faster local experiments on GB10

**Group similar requests first. Then refill finished slots during generation.** Both experiments can use the original BF16 student, the current tokenizer and the same editable PyTorch modules. The [kernel benchmark](RESULTS.md) already found a throughput gain at fixed length. The remaining opportunity is visible in the actual prompt and response lengths.

## How much padding is there?

[batch_audit.py](batch_audit.py) replayed the 550 baseline student outcomes, including 19 follow-up calls. It reconstructed the prompts with the local tokenizer and checked every retrieved passage ID. The same 569 calls contain 115,978 prompt tokens and 3,857 generated tokens including end markers.

| Static schedule | Padded prompt positions | Useful prompt share | Scheduled output positions | Useful output share |
|---|---:|---:|---:|---:|
| Original, 16 | 359,885 | 32.2% | 17,225–20,946 | 18.4–22.4% |
| Grouped, 16 | 138,129 | 84.0% | 11,353–12,102 | 31.9–34.0% |
| Grouped, 32 | 164,945 | 70.3% | 15,642–16,342 | 23.6–24.7% |

Grouping sorts the initial queue by domain, condition and character length. Follow-ups still join the end. With the same query paths, grouping at 16 cuts padded prompt positions by 62%. Output counts are bounded because the logs combine all calls for each task. Within a static batch, each sequence occupies a slot through the longest response. The grouped rows project the original lengths onto new schedules. Actual answers can change with batch composition. Larger batches can run faster even with more padding, so time each run.

```bash
python3 batch_audit.py .local/results/student-direct-48.jsonl --batch 16 32
./torch-run batch_audit.py .local/results/student-direct-48.jsonl --batch 16 32 \
    --tokenizer /models/Ministral-3-3B-Reasoning-2512/e050096d628a3d9f2bd6ee4123ffe09c252edfab
./torch-run pilot.py student --grouped --batch 16
```

The first command needs only the saved pilot and dataset. The second runs the tokenizer on CPU in the project image. The third actually measures the grouped GPU path. Use [report.py](report.py) to compare scores.

### Follow-up GPU run

With kernels enabled, grouping at 16 took **41.9 seconds** for all 550 outcomes compared with **96.8 seconds** in the original order. Both had 197 exact matches. Three cases improved and three regressed. These single-pass results exclude load time. The projection above used the standard student logs, while the measured comparison kept kernels enabled on both sides. See [results](RESULTS.md). Reproduce the grouped run with `./torch-run pilot.py student --kernels --grouped --batch 16`.

### Time outside generation

On the 14B model about 152 seconds elapsed from the first PyTorch initialization messages to the first scored batch. That interval includes loading, transfer to the GPU, kernel setup and the smoke test. All 550 direct outcomes then took 95.5 seconds and 100 staged outcomes took another 114.0 seconds. The model stayed resident between those two passes. Queue time and downloading are excluded. For a short intervention study the biggest avoidable cost may be repeated startup. Time each stage of loading independently before attributing it to disk bandwidth or GPU compute.

## Student experiments in priority order

1. **Keep the model loaded.** Try grouped batches of 16 and 32 separately for the direct and 1,024-token workloads. Use `--with-staged` to avoid a second load. Record startup separately. The short-answer pass and the longer reasoning pass can have different winners.
2. **Try [Transformers continuous batching](https://huggingface.co/docs/transformers/en/continuous_batching).** Give the scheduler a queue larger than its active batch. Preserve the exact unpadded input token IDs from [infer.py](infer.py). The installed Transformers 5.27.1 exposes the following API on the Mistral3 wrapper. I checked the signature and instantiated the configuration on CPU. GPU compatibility and speed still need measurement.

```python
from copy import deepcopy
from transformers.generation import ContinuousBatchingConfig

config = deepcopy(student.model.generation_config)
config.do_sample = False
config.max_new_tokens = 48
schedule = ContinuousBatchingConfig(
    max_requests_per_batch=16, max_batch_tokens=2048, max_memory_percent=0.25,
    auto_switch_to_flash=False, use_cuda_graph=False, use_async_batching=False,
    allow_block_sharing=False,
)
outputs = student.model.generate_batch(
    inputs=prompt_ids, generation_config=config,
    continuous_batching_config=schedule, warmup=False,
)
```

Check every result for errors, verify its prompt IDs and process `generated_tokens` with the same EOS and truncation rules. Use one persistent manager for actual search rounds so each completed query can submit its follow-up immediately. First isolate scheduling with SDPA. Then test graph replay and prefix sharing separately.

3. **Measure cache reuse at realistic page sizes.** Sorted prompts reveal 48,854 repeated prefix tokens. With perfect retention and complete pages, only 1,792 of those positions fit the default 256-token pages. At 32 tokens, 40,256 fit. Try `page_size=32` with `allow_block_sharing=True`, record actual hits and measure the cost of managing more pages. [Prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) accelerates prompt processing. Long answers still require decoding.
4. **Keep a simple fallback.** For stable shapes, try [static KV cache](https://huggingface.co/docs/transformers/en/kv_cache) with `cache_implementation="static"` on ordinary `generate`. Bucket prompt lengths to limit compilation. Compare cold and warm times. If testing vLLM for bulk rollouts, its installed registry includes `Mistral3ForConditionalGeneration`. Use [text-only mode](https://docs.vllm.ai/en/latest/configuration/engine_args/#--language-model-only), pass the same prompt IDs and decode with the original tokenizer. Keep the Transformers path for editing weights and collecting activations.

## Teacher experiments

The [DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) shares memory and bandwidth with the CPU. Keep student and teacher runs sequential. In vLLM 0.27.1, the current four-sequence limit controls simultaneous work even when the harness submits 16 prompts.

- Keep Marlin experts, the 8,192-token context and the current precision fixed. Disable `enforce_eager` and try [decode-only CUDA graphs](https://docs.vllm.ai/en/latest/design/cuda_graphs/) with `compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 3, 4]}`. Confirm the resolved mode in startup logs. Compare compile time, steady-state latency and memory. Test [concurrency](https://docs.vllm.ai/en/latest/configuration/optimization/) at eight only if memory permits and monitor cache preemptions.
- For long answers at low concurrency, [NVIDIA’s Spark recipe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4#vllm-on-dgx-spark) uses the separate [5.88 GB MTPv2 head](https://huggingface.co/nvidia/Nemotron-3-Super-120B-A12B-BF16-MTPv2/tree/main), three draft tokens and Triton for the draft experts. The installed image includes Nemotron MTP support. Test [speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/) only after measuring the plain teacher. Count accepted tokens, verification time and total completed tasks per second. Short answers leave little room to recover the extra work.
- Once generated, reuse verified demonstrations across student variants. Key them by teacher revision, inference configuration, prompt IDs, evidence snapshot, tool policy and decoding settings. Keep evaluation cases out of training.

## What counts as faster?

Compare at least three warm repetitions in alternating order. Record cold load and compilation, elapsed time including retrieval, peak shared memory, generated tokens, paired wins and regressions, both-support retrieval, abstentions and truncations. Use **verified correct outcomes per minute** alongside fixed-token throughput. Freeze the backend, batch ordering and precision across each weight-edit comparison. Reset KV and prefix caches after every weight change. Retain the original BF16 checkpoint and reversible edits before testing any quantized export.

## Faster local loading

The initial two 8B runs spent roughly 100–130 seconds between the first PyTorch messages and the two prompt checks. When comparing Theta sizes I also tested `Student(..., direct=True)`. This passes a CUDA device map to the loader and disables memory mapping. The first timed 8B constructor took 12.88 seconds. The 8B control and direct-edit measurements agreed exactly across the two loading paths. The intervals have different boundaries and different cache conditions. Use the new path when memory permits, and record peak memory separately. Disabling memory mapping can temporarily increase RAM use.

## Faster checkpoint validation

On the GB10, the original 3.22B training run spent roughly a minute between its development evaluation and completing the checkpoint. In a 64 MiB device-to-host probe, copying to ordinary memory took 698 ms. A fresh pinned buffer took 13.4 ms to allocate and 1.3 ms to fill. Those single timings include different allocation behavior and should not be interpreted as end-to-end speedups.

[The snapshot helper](host_snapshot.py) stages each distinct parameter in pinned CPU memory, reuses the copy for tied embeddings and synchronizes before computing a fingerprint or saving. This needs room for the CPU snapshot alongside the model. On the 3.22B model, staging took 2.17 seconds, the fingerprint finished at 5.09 seconds and saving finished at 8.26 seconds. We loaded that test export and verified the same fingerprint as the prior checkpoint in 17.76 seconds total. The direct and staged checkpoint paths produced the same named parameter values. This benchmark covers parameter handling only. It does not measure decoding throughput.
