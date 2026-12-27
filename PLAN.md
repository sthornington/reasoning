# Research plan for conserving intelligence

**Judge the student by the teacher’s reasoning and decision quality.** The [project objective](MISSION.md) takes precedence over the exploratory thresholds and historical schedule below. Minimize total deployment cost while keeping all reasoning, logic, judgment and tool performance. Ignore the historical recall experiments for future runs. Factual recall has zero weight in every selection decision. The student should keep the knowledge that helps it understand research and identify what evidence to seek.

The [120B transfer experiment](reports/transfer.md) measures partial progress. It cannot establish parity on open-ended research. The [question-only search check](reports/research-audit.md) exposes a gap hidden by giving the student its first result. Extend that evaluation to unfamiliar decisions and a new source collection without supplying the first document or a suggested query. Compare decisions, sources, uncertainty and responses to corrected evidence against the teacher, with the same tool access and sufficient deliberation time. Evaluate the exported artifact separately.

## Earlier 3B decision

The [local prototype](CORE.md) is 6.04% smaller than the 3B text parent. The [fresh comparison](reports/audit.md) measures the same training with and without the cut. The smaller model got 199 versus 214 short reasoning problems and 126 versus 126 supported searches. The remaining arithmetic gap and single-seed evidence argue for more local work before any hardware expense. The agenda below records the original proposal.

## The 24-hour decision

The first feasibility test asks whether a physically smaller model still solves fresh problems, speaks coherently, finds missing information and follows new evidence. A fall in trivia accuracy by itself earns no credit. The first day should produce a measured trade-off curve, a reloadable candidate if one qualifies, and a decision about scaling. A negative result is useful if it rules out a proposed compression method.

Use one local GB10. The clock below is a proposed allocation of active research time, with checkpoint downloads and the [completed pilot](RESULTS.md) as preparation. The 24-hour schedule is a proposal. No paid resources are part of this run.

### Decision after the first 3B pilot

The first causal ranking failed the matched controls. Even a 12.5% width cut damaged language prediction and short answers. The [fresh record test](RESULTS.md#does-it-use-evidence-better-or-copy-it-more-readily) implicates layer 6 in how the model weighs the prompt against recall. Prioritize reversible tests of small groups in layers 6 and 12, using the same evidence under opposite instructions. Require a gain on both instructions together and check whether the model can still write a query containing the same name. First address the 8B format and truncation problems. Use calibration examples with chat formatting, queries, answers and stop tokens alongside prose. Recheck full-width identity and start at or below 6.25% on the 3B model. Defer the aggressive cuts in the schedule until smaller cuts preserve useful behavior. If they fail, use the remaining time for verified search distillation and fresh evaluations.

### Interpretation comes first

Before treating a cut as purposeful, state which held-out behavior it should affect, locate the candidate components and check that prediction with reversible interventions. Compare with same-layer, activity-matched alternatives and restoration. Apply the [weight-space protocol](WEIGHT_SPACE.md) before selecting cuts in each parent. An ordinary activity ranking and random pruning are compression controls. Their results cannot establish that particular parameters contain trivia. Keep them separate from causal findings.

### Three questions with different controls

1. **How much does the dense model need?** For each parent, physically remove feed-forward channels. Plot retained reasoning, language, supported search, abstention and closed-book recall against actual text weights removed. A steep drop in accuracy means the current method destroyed useful computation. It does not establish a minimum possible model size.
2. **Can a bigger parent yield a better model at fixed size?** Compare the half-width 14B descendant to native 8B. Also compare two physically pruned descendants near 7B. Keep precision, tools, prompt budget and inference settings fixed. Give the smaller parent the same amount of additional training in a separate control. Compare both byte size and correct answers per minute.
3. **Does a bigger teacher transfer more?** Start identical copies of the 3B student. Use 3B self-training, 8B and 14B teachers on the same verified examples with matched action and answer token budgets. Include untouched and answer-only controls. A better student supports transfer, while a better directly pruned descendant supports extraction. The two findings can differ. [Distillation Scaling Laws](https://arxiv.org/html/2502.08606v1) gives empirical reasons to test for a teacher–student capacity gap.

## Dense parents and size targets

The [3B](https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512/tree/e050096d628a3d9f2bd6ee4123ffe09c252edfab), [8B](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512/tree/f92c85ca4ef2ea45cb3f5ac7445ff8243a997460) and [14B](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512/tree/5d85865c0abc856c74b7e34088d66660f3d6db40) are Ministral 3 Reasoning checkpoints. Nemotron supplies a separate comparison. It is excluded from the dense scaling trend. I checked the original text parameter counts directly against the local safetensors headers. The 3B model shares its input and output matrices. The 8B and 14B models have separate ones. The smaller budgets are calculated from each proposed width.

| Parent | Channels retained per layer | Text parameters | BF16 weight GiB | Purpose |
|---|---:|---:|---:|---|
| 3B | 9,216 | 3.429B | 6.39 | Fast calibration and distillation target |
| 3B | 6,912 | 2.877B | 5.36 | First export, 25% width cut |
| 8B | 14,336 | 8.490B | 15.81 | Native comparison |
| 14B | 16,384 | 13.506B | 25.16 | Main dense parent |
| 14B | 12,288 | 10.989B | 20.47 | Moderate compression |
| 14B | 8,192 | 8.473B | 15.78 | Within 0.2% of native 8B |
| 8B | 10,752 | 6.992B | 13.02 | Both parents compressed |
| 14B | 5,760 | 6.979B | 13.00 | Within 0.2% of pruned 8B |

Each removed channel eliminates one row of each input projection and one column of the output projection. For 14B that saves 3 × 5,120 weights per layer per channel. Half-width is a serious stress test. Keeping attention, norms and embeddings puts the 14B text model's floor at 3.440B even with the entire feed-forward path removed. A practical 3B descendant will require cross-model distillation or further architecture changes. All size comparisons exclude the vision encoder. Different depths, training histories and head tying limit causal claims about parameter count.

## Single-GPU schedule

| Hours | Work and deliverable | Decision |
|---|---|---|
| 0–2 | Freeze data, prompts, tokenizer revisions and metrics. Time 32 examples per parent and a block refit. Validate unmodified models with short and bounded longer answers. Save parent predictions, scores and timings. | For a task at floor or ceiling, revise difficulty on development data only. If 14B has no advantage anywhere, test harder novel problems before using it as a teacher. |
| 2–5 | Start with the 3B causal probe. Run the compression controls at 12.5% and 25% width cuts. Compare random removal, activation ranking, then identical ranked channels plus self-distillation. Repeat the informative cut on three independent calibration samples. | If ranking loses to random or the model degenerates, check shape, tokenizer and zero-cut identity, then back off to 6.25%. |
| 5–9 | On 8B and 14B, collect paired activations on memory recall, supplied answers, language, calculation and query generation. Screen 6.25%, 12.5% and 25%. Use one random control per size, three seeds at the selected point. | Identify the largest cut still within the development limits. Plot absolute and parent-relative scores for every cut. |
| 9–13 | Compare general activation ranking to protection of reasoning and search channels. Test restoration of high-ranked versus random removed channels. Refit down projections with equal calibration tokens, comparing ordinary prose with verified tasks. | If the specialized ranking fails to beat ordinary pruning, retain the simpler method. If direct cuts collapse, compare progressive pruning with recovery after each cut. |
| 13–17 | Attempt the 14B to 8.47B comparison using the best development method. Add the matched 7B comparison only if the larger model remains coherent. Reload a compact model in a fresh process and check saved bytes, logits, outputs and peak memory. | If a 50% width cut is destructive, record failure and use the strongest smaller cut. Never extrapolate success from a mask. |
| 17–21 | Test transfer into a fixed 3B student using short verified search actions and answers. Start with 256 matched tasks, one pass, rank-8 adapters on attention query/value projections, identical optimizer settings and token caps. Run a smaller timed batch first. | If time is tight, compare 8B versus 14B on identical rows first. Report verification yield on all attempted teacher examples. Defer extra seeds before sacrificing the untouched test. |
| 21–24 | Evaluate locked candidates and baselines once on the sealed split. Compute paired uncertainty, compare quality at matched bytes and latency, export or reject candidates and write the hardware decision. | Stop new training at hour 21. A wide interval means inconclusive. Preserve the negative cases. |

After each stage, re-estimate remaining time from measured seconds per batch and available memory. The short 3B timing is not a throughput forecast for larger parents. Reuse the loaded model for several edits, reset caches after each edit and restore original tensors between independent arms. If projected cost exceeds the window, retain the native 8B versus compressed 14B comparison, one fixed-student comparison and the held-out evaluation. Keep a record of skipped arms. Day one can establish direction. It cannot establish a scaling law.

## Data and scoring

- **Separate data before fitting.** Use 2,048 fresh calibration problems, 256 development problems and a sealed set of 1,024 underlying problems. Split by entity and template before generating variants. Put a whole relation family in the sealed set. Record generator versions, seeds and file digests. Exclude the pilot and its prompt variants from the final test.
- **Balance the sealed set.** Use 256 problems each for novel logic/arithmetic, multi-record reasoning with evidence supplied, multi-hop search and recall with an independently verified source. Give each retrieval problem a changed-record and a missing-record twin. Count each family once in uncertainty estimates. Mix tasks that need no tool with those requiring search. Include both ordinary and obscure facts and paraphrase subsets. Keep general prose and short instruction-following checks separate.
- **Measure cognitive retention.** Report absolute correct answers, regressions on previously solved cases, new successes and correct-on-both counterfactuals. For search, record unnecessary calls, missing calls, entity selection, retrieval of both records, supported answer accuracy and the result with ideal evidence. Measure explicit abstention separately from errors, loops and truncation. Inspect blinded samples of language and instruction use alongside held-out token loss. Token loss is comparable only under a common tokenizer.
- **Control confounds.** Match the number of calls, returned documents, prompt and output budgets, batch groupings and precision. Give every arm the same local index and query cleanup policy. The [pilot](RESULTS.md) showed retrieval can improve without any weight edit. For the open question of factual specialization, compare answering the same question from memory and from supplied evidence. Restrict claims about forgetting to facts the parent knew across paraphrases.
- **Check causality.** Rank by mean squared post-gate activation times squared down-projection column norm. For the specialized variant, normalize each task class within a layer and protect channels with high scores on language, reasoning, copying and query generation. Compare the result with removing channels of similar ordinary activity but different recall preference. Shuffle the task labels as a control. Use no answer-key data from the test split. For recovery, teach the smaller block to reproduce its unedited output via ridge regression. Evaluate the same indices before and after recovery.
- **Keep transfer honest.** A teacher sees only the student's available evidence at each action. Verify queries, supporting documents, arithmetic and final answers. Mask retrieved text from the training loss. First compare teachers on their common verified subset, then report yield and unique wins separately. Check output correctness without a teacher present. Defer the [JEPA objective](JEPA.md) until simpler retrieval and imitation controls are measured.

## Proposed spending criteria

These are working thresholds chosen for the study. Report raw numbers and uncertainty even when they miss the thresholds.

1. **Compression signal.** Seek at least 15% fewer text weights after reload, at least 95% of the parent's absolute accuracy on novel reasoning and supplied evidence, and at most five percentage points lost on supported search, instruction following and correct abstention. Flag more than 0.1 nat/token of language loss or a two-point increase in malformed or truncated output. Require a clear advantage over same-size random removal. A candidate that preserves little of a weak parent is uninformative.
2. **Larger-parent signal.** Seek at least three percentage points of absolute gain on a preregistered, equally weighted reasoning and supported-search score at matched final size. Require a positive lower endpoint on a paired 95% interval by underlying problem, consistent direction across seeds and no material language or abstention regression. Replicate on an unseen family. If only indirect transfer succeeds, scale the teacher experiment separately.
3. **Hardware bottleneck.** Measure startup, CPU retrieval, tokenization, prefill, decoding, refitting, peak resident memory and time per supported correct answer. Measure GPU utilization and a short profile of matrix operations and memory traffic. Grouping alone cut the pilot from 96.8 to 41.9 seconds. A slow pipeline by itself says little about FLOPs.
4. **Purchase or rental decision.** Stay local if the evidence above is missing. If capacity limits a validated experiment, first try the next larger dense parent that fits the GB10. A [512 GB Mac Studio](https://www.apple.com/mac-studio/specs/) is a capacity option for larger resident checkpoints. Budget weights, caches, activations, fitting scratch space and OS memory, and benchmark an equivalent MLX or Metal path first. CUDA performance will not transfer directly. If runtime limits a validated experiment, quote a short single-H200 or single-node benchmark on the exact job. [NVIDIA lists 141 GB HBM3e per H200](https://www.nvidia.com/en-us/data-center/h200/). Eight GPUs require sharding or independent parallel jobs. Compare one versus multiple workers on completed experiments per dollar, including initialization, idle time, storage and transfer. Rent eight only if memory demands it or measured speed and cost justify parallel runs. Require explicit authorization, a price ceiling and an automatic stop before spending.

**Keep the experiments local for now.** No paid resources are required to establish the first compression and transfer signals.
