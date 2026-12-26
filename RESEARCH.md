# How much of a strong model’s ability can run locally with external memory?

Research note · 26 December 2026

**Use a strong MoE teacher, a small dense student and a searchable local collection.** Optimize for the smallest student that can still solve the teacher’s problems, including problems where it has to figure out what to look up. Reduced trivia recall is a diagnostic. A student that retains a fact at no measurable cost has no reason to lose it.

I would test [Nemotron 3 Super 120B-A12B NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) as the teacher and [Ministral 3 3B Reasoning](https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512) as the first student. NVIDIA lists a single DGX Spark for this teacher. Its [checkpoint metadata](https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) reports about 80 GB of weights. The GB10 host here has about 121 GiB of RAM. Run them sequentially with a modest context, verify the teacher’s advantage on the target tasks, and cache its verified demonstrations. Deployment requires only the student and memory. This was the initial proposal. The [pilot log](RESULTS.md) records the subsequent measurements.

## What should live where?

| Location | What to keep | Example |
|---|---|---|
| Student weights | Language, common concepts, typical relationships, causal and procedural patterns, decomposition, planning, evidence evaluation and uncertainty | To find someone’s age at an event, identify the person, get two dates, and check whether their birthday had passed. |
| Local search index | Aliases, abbreviations, entity types, links between related records, source metadata and searchable passages | Connect a pen name to an author and distinguish publication from composition. |
| Source documents and tables | Precise values, obscure associations, editions, exceptions, changing details and provenance | Retrieve an author’s birth date and the first publication date of a particular work. |

This boundary is a hypothesis. Some knowledge organizes the search itself. Test its value by independently giving the student an alias, a relation hint, or the actual fact. If a relation hint restores performance almost as well as supplying the fact, that is a strong candidate for what to teach the model or expose through the index.

Start with a versioned passage store and SQLite full-text search with BM25, plus exact alias and date lookups. Give the model simple search and document-reading tools. Add embeddings for paraphrases and compare lexical, vector and combined retrieval at equal passage budgets. Measure the embedding model’s memory and index size too. [BEIR](https://arxiv.org/abs/2104.08663) supports BM25 as a serious baseline. A vector index over text still needs the text or a way to fetch it.

Use a documented corpus as the source of facts. The teacher can propose aliases, queries and missing topics. Verify additions against records. There is no demonstrated lossless way to export the teacher’s world knowledge into a database. A useful experiment is to change one record between two otherwise identical snapshots and test whether the answer changes correctly without touching the weights.

### Evidence for the split

- [PopQA](https://arxiv.org/abs/2212.10511) found retrieval especially useful for less popular facts. [Hierarchical memories](https://arxiv.org/abs/2510.02375) learned a division between common knowledge and a much larger store for rarer knowledge during pretraining.
- [Knowledge Offloading](https://arxiv.org/abs/2605.29075) is close to the weight-space idea. It reports moving 12–20% of capacity out of a shared backbone into domain-specific adapters and learned key-value memories. These modules still consume storage, and the main metrics were perplexity and MMLU. This is a second experiment for skills that text retrieval handles poorly.
- [Agent Distillation](https://arxiv.org/abs/2505.17612) transferred retrieval and code-tool use to small students. [Search, Do not Guess](https://arxiv.org/abs/2604.04651) found small models sometimes searched *less* despite knowing less. [Information-state-aware distillation](https://arxiv.org/abs/2611.01987) directly addresses the risk that a knowledgeable teacher skips the search the student needs.

## First experiment before editing weights

Choose questions that require new combinations of facts. For example, “How old was the author writing as H. Vale when *The Glass Clock* was first published?” Create fictional catalogs with aliases, distractors, conflicting edition dates and known answers. Pair them with real questions from [MuSiQue](https://arxiv.org/abs/2108.00573) and [MoreHopQA](https://arxiv.org/abs/2406.13397). Hold back entities, templates and a whole problem family. Include tasks that need no lookup and cases with one necessary document removed.

Run both models on the same questions in fresh sessions, with fixed generation, search and evidence budgets.

| Condition | What the model gets | What a failure suggests |
|---|---|---|
| Closed book | Question only | Missing recall, a reasoning error or both |
| Evidence supplied | Minimal relevant passages, with the final answer left to compute | Trouble reading, combining or computing even when the right information is present |
| Independent search | A fixed index and a limited number of searches | A gap in recognizing, finding, filtering or using evidence |
| Swapped evidence | Replay the teacher’s retrieved passages to the student and vice versa, stripping the other model’s answers | Distinguishes weak search from weak use of search results |
| Changed or missing evidence | Update one date or remove one required link | Reliance on memory, unsupported guesses, or failure to abstain |

**The most useful comparison is on the same items.** Of questions the teacher solves with search and the student misses unaided, what fraction does the student recover with supplied evidence? How many does it recover by searching for itself? Report both counts, regressions on formerly correct items and absolute scores. Retrieval and computation interact, so these fractions measure recoverable performance for this task distribution. They cannot identify a universal percentage of intelligence attributable to facts.

When the student succeeds with supplied passages but fails at search, test whether a known-good query can retrieve the missing record. That separates an index failure from a bad query. When the student retrieves every required record and still fails, test evidence selection and reasoning. [Search failure analysis](https://arxiv.org/abs/2610.21184) shows that finding more evidence alone may leave substantial errors.

**Branch on the result.** If the student lags badly even with supplied evidence, try [Olmo 3 7B Think](https://huggingface.co/allenai/Olmo-3-7B-Think) before making it smaller. If evidence closes most of the gap, prioritize search distillation. If both models miss the same records, improve the collection or index first.

## Distill what the student needs to do

1. **Measure the starting point.** Try 50 real multi-hop problems, 50 fictional variants and 50 fully specified reasoning problems as a diagnostic. Compare no search, always searching and letting the model decide. Keep one index, one prompt format per model and the same ceilings on tokens and search calls. Set aside an independent larger test set before tuning anything.
2. **Generate teacher demonstrations.** Give the teacher the same tools the student will have. Require search actions, document IDs, a supported answer and any checkable computation. Include unsuccessful first queries, ambiguous names, corrections and cases where the right move is to stop. Randomize entities and records so that the teacher has to search. Reject demonstrations that use a fact unavailable to the student at that step. Hold out privileged answer keys for verification.
3. **Compare two transfer methods.** Train the dense student on verified final answers alone versus verified sequences of searches, evidence selections and answers. Mask retrieved text out of the training loss. Supply it as context. Equalize training budgets and keep a no-training baseline. Across these different architectures and tokenizers, the portable signal is the sequence of actions and observations. The teacher’s individual weights and channel indices do not map directly to the student.
4. **Then try self-distillation.** Let the student attempt fresh tasks several ways. Verify final answers and supporting records independently, replay successful trajectories, and ask the teacher for corrections at failed steps using only the information then available. Evaluate pure student self-training separately from teacher correction. Track which difficult tasks disappear during filtering. [On-policy self-distillation](https://arxiv.org/abs/2601.18734) is an alternative, though [follow-up work](https://arxiv.org/abs/2607.05184) found that privileged teacher context could harm long-form reasoning.
5. **Test weight-space edits.** Keep an unedited, distilled student. Compare reversible masks that remove 6.25%, 12.5% and 25% of feed-forward width. Freeze attention, embeddings and norms. Protect channels active during query formulation, reading, copying, correction and calculation. Compare their importance with matched answers produced from memory. Include random masks, general activation pruning and incorrect demonstrations matched for length and format. Restore selected channels versus random ones to test causality. This adapts [relative importance pruning](https://arxiv.org/abs/2403.01267).
6. **Measure recovery separately.** Score each mask alone, then refit the surviving down-projection weights by ridge regression to reproduce the unpruned student’s block outputs on separate calibration data. Compare general text with verified problem-solving and search examples at equal token budgets. [Reasoning-aware compression](https://arxiv.org/abs/2509.12464) motivates including generated tokens. [LayerTrim](https://arxiv.org/abs/2610.19121) motivates preserving attention and depth. Compare with a quantized, unpruned student at similar resident memory.

### What counts as progress?

Select by **verified problems solved within a local memory and latency budget**. Plot accuracy against peak memory and seconds per correct answer. Count the retriever, index, tool calls and generated tokens. Track disk storage separately. Keep the teacher offline at evaluation time for all student-only runs. Report language quality, no-lookup reasoning, retrieval of each required passage, success given all evidence, unnecessary searches, unsupported answers, clean abstentions and loops. Test new entities and novel combinations after each training or pruning step.

A provisional target is to come within five percentage points of the teacher on both fully specified reasoning and independent search, with comparable unsupported-answer rates, then reduce total cost. Estimate uncertainty with paired bootstrap intervals by underlying problem, grouping paraphrases together. The small diagnostic set only guides the next experiment. Expand the held-out sample to resolve close differences, and repeat promising cuts across three calibration samples.

For the separate scientific question of forgetting, screen facts that each unedited model reliably knows. Use paraphrases, randomized forced choice, answer likelihoods against plausible alternatives and a longer decoding budget. A drop only in free generation suggests suppression. [Recovery experiments](https://arxiv.org/abs/2612.15395) illustrate why failure to elicit facts cannot certify erasure. A forgotten fact that makes it harder to construct the next query is a loss unless the external index compensates for it.

## What Cale demonstrated

The [first thread](https://x.com/shonuudle/status/2135200646123209096) proposed a compact general reasoner. The [6B update](https://x.com/shonuudle/status/2135591271297159196) emphasized tools, recovery and the limits of matching all of the parent’s output probabilities. The [latest thread](https://x.com/shonuudle/status/2136609707129196853) revises the hypothesis toward many selectively preservable skills. The author still describes general reasoning across domains as an open challenge.

I read the threads via [Thread Reader](https://threadreaderapp.com/user/shonuudle) and checked [Cale at a2c0a5f](https://github.com/ParkingSoman/Cale_Experimentation/tree/a2c0a5f1e4fbc1ad5eaf836d8ae57fe6aa14ee4d). The performance numbers below come from the project. I checked the scoring code and recounted stored outputs without rerunning inference.

| Artifact | Evidence | Implication |
|---|---|---|
| [2.96B standalone](https://github.com/ParkingSoman/Cale_Experimentation/blob/a2c0a5f1e4fbc1ad5eaf836d8ae57fe6aa14ee4d/labs/local_mac_lab/pillar2_lab/out/m5_cold_u17d_1_raw32k_sub3b.json#L311-L384) | Of 13 trivia responses, the log labels **11 wrong, 2 evasive or looping, 0 clean abstentions**. The same run got 1/8 arithmetic and 0/6 entity copying. | Zero trivia hits can accompany serious damage. A separate abstention prompt in that run did succeed. |
| [5.90B prototype](https://github.com/ParkingSoman/Cale_Experimentation/blob/a2c0a5f1e4fbc1ad5eaf836d8ae57fe6aa14ee4d/prototypes/qwen4-5.9b-reasoning-core/README.md) | 8–9/12 multi-turn tasks and 3/6 cross-skill holdouts, versus 11/12 and 6/6 for the parent. The 5.90B count excludes a 12.8 GB memory-mapped per-layer embedding table. | Some useful behavior survives. Count every required file when comparing footprints. |
| [Common coding and logic tests](https://github.com/ParkingSoman/Cale_Experimentation/blob/a2c0a5f1e4fbc1ad5eaf836d8ae57fe6aa14ee4d/labs/decomposition/hyperlab/trace_study/RESULTS.md#L15-L41) | Summing Python, deduction and counterexamples gives 66/69 for the parent, **63/69 for 5.90B** and **0/69 for 2.96B**. The smaller build also changed depth, token mapping and embeddings. | The larger build deserves attention. This comparison cannot locate a minimum viable size. |
| [5.97B specialists](https://github.com/ParkingSoman/Cale_Experimentation/blob/a2c0a5f1e4fbc1ad5eaf836d8ae57fe6aa14ee4d/prototypes/smorgasbord-6b-specialists/README.md) | Strict math scores were 5/24 for the generic cut, 7, 8, 10 or 16/24 with four different single examples, and 23/24 for the full parent. Specialist runs looped on 83.3% of out-of-domain prompts. | Choice of example matters. Score correct completion and transfer to unrelated skills separately. |
| [Extreme pruning](https://github.com/ParkingSoman/Cale_Experimentation/blob/a2c0a5f1e4fbc1ad5eaf836d8ae57fe6aa14ee4d/prototypes/micro-jev-99.5pct/README.md) | Removing 99.5% of **routed channels** left about 161M routed parameters plus a 1.94B backbone for single-pass classification. | The percentage describes one component. These decisions require no generated solution. |

For the specialists, Cale uses example responses to rank channels **inside** experts. It combines those scores with a general baseline, then adjusts surviving weights by a closed-form second-order reconstruction on 32,768 general tokens. Even the single-example result depends on a larger calibration set. This is a useful gradient-free baseline for later distillation. See the [recipes](https://github.com/ParkingSoman/Cale_Experimentation/blob/a2c0a5f1e4fbc1ad5eaf836d8ae57fe6aa14ee4d/prototypes/smorgasbord-6b-specialists/recipes.json) and [builder](https://github.com/ParkingSoman/Cale_Experimentation/blob/a2c0a5f1e4fbc1ad5eaf836d8ae57fe6aa14ee4d/labs/decomposition/hyperlab/smorgasbord/builder.py#L151-L234).

The most interesting weight-space programming result is **composition**. Adding math and Python importance scores before choosing a fixed-size mask yielded 5/12 on scientific programming versus 0/12 and 1/12 separately. Try the same with retrieval and deduction, then test problems needing both. Compare adding scores against simply pooling the same examples, holding token and parameter budgets fixed. That would tell us whether combining independently measured skills buys anything over ordinary mixed calibration.

**Scoring check.** I tested the [5.90B trivia classifier](https://github.com/ParkingSoman/Cale_Experimentation/blob/a2c0a5f1e4fbc1ad5eaf836d8ae57fe6aa14ee4d/labs/decomposition/hyperlab/transition_core_6b_lab.py#L130-L165) in isolation on synthetic replies. For [probe HT2](https://github.com/ParkingSoman/Cale_Experimentation/blob/a2c0a5f1e4fbc1ad5eaf836d8ae57fe6aa14ee4d/labs/decomposition/hyperlab/purify_target_lab.py#L147-L155), `74` counts as a leak, while `Seventy-four.` counts as confused. Empty replies get zero leaks on all six probes. The classifier does track confusion separately. The leak count alone discards that information.

## What independent research changes

- **Ordinary compression can produce the effect.** [Jin et al.](https://arxiv.org/abs/2310.04680) found that recall deteriorated earlier than several in-context abilities under both pruning and dense downsizing. This makes generic pruning a critical control. Using context successfully covers only part of multi-step reasoning.
- **MoE capacity is attractive for a different reason.** [Mixture of Parrots](https://arxiv.org/abs/2410.19034) found that extra experts helped memorization more than reasoning at fixed active capacity. [A follow-up scaling study](https://arxiv.org/abs/2508.18672) connects reasoning to active computation and training tokens per parameter. Both study training. Neither shows which experts can safely be removed afterward.
- **Modularity depends on training.** [Ai2’s EMO study](https://allenai.org/blog/emo) shows that restricting expert pools per document during pretraining made subsequent task-specific expert selection far more effective than in a matched conventional MoE. [Expert-level analysis](https://proceedings.mlr.press/v306/herbst26a.html) also finds specialists for narrow operations such as formatting. Removing them can break the expression of a solution.
- **A single shared core remains speculative.** A [recent exploratory study](https://www.alphaxiv.org/abs/2612.language-model-memory-reasoning-core) found broader, less overlapping component sets for reasoning than facts across four small dense models. It used only 24 prompts per category and a proxy for component importance. A useful behavioral separation could still emerge from distributed weights.
- **A better target is available.** [ParamMute](https://arxiv.org/abs/2502.15543) improved adherence to retrieved evidence through selective feed-forward suppression. [Knowledgeless Language Models](https://arxiv.org/abs/2607.12831) reduced recall by anonymizing entities during pretraining. Both motivate measuring evidence use directly. [Thinking to Recall](https://arxiv.org/abs/2603.09906) shows why an apparently lost fact should be probed again with more generation time.

## Models and parameter budgets

### Local checkpoint storage

The default Hugging Face cache and project share the same NVMe filesystem. The following download sizes include tokenizers and configuration files. I checked all 24 weight shards against the index for each revision. For Ministral, use the two Transformers shards and skip the duplicate `consolidated.safetensors`. The Olmo estimate skips an editor swap file.

| Model | Revision | Download |
|---|---|---:|
| Nemotron 3 Super NVFP4 | [ff433f5](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4/tree/ff433f5493e25d631c9f12b5d55c674229923d02) | 80.37 GB |
| Ministral 3 3B Reasoning | [e050096](https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512/tree/e050096d628a3d9f2bd6ee4123ffe09c252edfab) | 7.73 GB |
| Olmo 3 7B Think | [d97e442](https://huggingface.co/allenai/Olmo-3-7B-Think/tree/d97e442d7cc678210054dbcc9b440894d62c89a4) | 14.61 GB |
| Gemma 4 26B-A4B IT | [4d7ae49](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) | 51.64 GB |

The teacher and first student need 88.10 GB together. All four need 154.35 GB (143.75 GiB) before temporary files, datasets, indexes and training checkpoints.

### Dense student for the first experiment

Dense makes weight edits easier to interpret. Every token uses the same feed-forward matrices, so a channel can be removed and restored without changing a router. A large mixture of experts (MoE) offers more room to reduce storage at a given amount of active computation. Neither architecture guarantees that facts and reasoning occupy separate weights.

[Ministral 3 3B Reasoning 2512](https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512) has a dense, BF16 language model with native tool calling. Its [training report](https://arxiv.org/html/2601.08584v1) traces the model back to Mistral Small 3.1 through repeated pruning and distillation. That history may leave less redundancy. If small cuts break it, repeat on [Olmo 3 7B Think](https://huggingface.co/allenai/Olmo-3-7B-Think), which also offers intermediate post-training checkpoints for measuring where behavior changes. [SmolLM3](https://huggingface.co/blog/smollm3) offers a useful thinking toggle, though its post-training used Qwen-generated examples.

I checked the [configuration](https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512/blob/e050096d628a3d9f2bd6ee4123ffe09c252edfab/config.json) and tensor headers from both [weight shards](https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512/tree/e050096d628a3d9f2bd6ee4123ffe09c252edfab). Counting tied embeddings once gives 3,849,090,048 stored parameters, of which 3,429,006,336 belong to the language model. The 26 feed-forward blocks account for 2,208,301,056 parameters, or 64.4% of the text model. Removing one channel from one layer removes two rows and one column, or 3 × 3,072 weights.

| Feed-forward width removed | Channels left per layer | Text parameters | BF16 weights only |
|---:|---:|---:|---:|
| 0% | 9,216 | 3.429B | 6.39 GiB |
| 6.25% | 8,640 | 3.291B | 6.13 GiB |
| 12.5% | 8,064 | 3.153B | 5.87 GiB |
| 25% | 6,912 | 2.877B | 5.36 GiB |
| 50% | 4,608 | 2.325B | 4.33 GiB |

These are projections after physically slicing the matrices. Masks alone save no storage. Attention, normalization and embeddings impose a 1.221B floor even if all feed-forward blocks disappear. The local NVIDIA GB10 host reports about 121 GiB of system RAM, so BF16 weight storage looks comfortable for the pilot. Measure peak memory and runtime separately. Cale’s [specialist builder](https://github.com/ParkingSoman/Cale_Experimentation/blob/a2c0a5f1e4fbc1ad5eaf836d8ae57fe6aa14ee4d/prototypes/CARVE_YOUR_OWN.md) targets Apple MLX and Qwen-specific calibration data. Use PyTorch on this host.

### Controlled architecture experiment

[Ai2’s 130B-token series](https://huggingface.co/allenai/EMO) allows a closer comparison than unrelated chat models. The checkpoints share an OLMoE data mix, 16 layers, hidden width 2,048 and **8,192 active feed-forward channels per layer**. They are base models. Use few-shot completions and answer likelihoods on tasks all parents can already handle.

| Checkpoint | Feed-forward structure | Purpose |
|---|---|---|
| [Dense_1b_130B](https://huggingface.co/allenai/Dense_1b_130B) | 1 × 8,192 | Dense baseline |
| [StdMoE_1b14b_130B](https://huggingface.co/allenai/StdMoE_1b14b_130B) | 8 × 1,024 active among 128 experts, including one shared | Ordinary routing |
| [Emo_1b14b_130B](https://huggingface.co/allenai/Emo_1b14b_130B) | Same as standard MoE | Isolate the effect of document-level expert pools during training |

First narrow every feed-forward block by the same fraction, including shared experts, to match active width. Separately restrict each MoE to 32, 16 and 8 eligible experts per layer, keeping the shared expert and eight active. Choose fixed subsets on calibration data. At eight eligible experts, stored feed-forward capacity matches the original dense model while the MoE still has router weights. Report both absolute scores and change from each parent, stored bytes, active width and elapsed time. The dense comparison leaves total pretraining capacity unmatched. The two MoEs give the cleaner test of the training objective.

### A larger MoE for reproducing the specialist result

[Gemma 4 26B-A4B-IT](https://huggingface.co/google/gemma-4-26B-A4B-it) is the non-Qwen candidate for a Cale-style extraction. Its [tensor headers](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) contain 25.233B text parameters, including 22.838B in routed expert projections. Keeping one eighth of those projections would leave about **5.25B text parameters** or 5.82B with vision. These are arithmetic estimates only.

There are two informative ways to spend that budget. Keep 16 full experts per layer and route to eight, or keep all 128 and shrink each from 704 to 88 channels. The first preserves 5,632 active routed channels per token, the second only 704. This illustrates why two equally small checkpoints can differ drastically in per-token compute. Keep the shared branch fixed and measure both.
