# Can a 3B student learn what a 120B teacher does better?

This experiment tests transfer across architectures. A large model supplies short answers to new problems. The small model gets those answers as its only new supervision in the teacher arm. Both models remain available locally for direct comparison. Success requires better answers on new questions at a much smaller deployment footprint.

## The measurement

Our starting point is the [3.22B text core](CORE.md) from Ministral 3. It already had a ridge refit and 1,947 training examples. It can answer short questions and write search queries. The new teacher is [NVIDIA Nemotron 3 Super](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4), a mixture of experts with roughly 120B total and 12B active parameters. The downloaded files contain 74.8 GiB of weights. The student is dense, and uses a different tokenizer and architecture. We will compare model size, active parameters, and stored bytes separately.

The method can use a future trillion-parameter teacher that runs on other hardware. The teacher provides an offline set of prompt and answer pairs. The student learns locally and needs no connection to the teacher after training. This protocol tests behavior on specific tasks. It cannot establish that the student has acquired all of the teacher’s capabilities.

## Development screen

The original 3.22B candidate and a dense Ministral 14B teacher were screened on six families of new prompts. All had a 12-token short-answer limit. Score only completed outputs with the expected answer, ignoring case and surrounding whitespace. The 14B model provided the clearest advantage on multiplication followed by subtraction. We selected four families before seeing any Nemotron test results.

| Skill | Small core | Full-width trained 3B | 14B | Cases |
|---|---:|---:|---:|---:|
| Equal groups, then subtraction | 9 | 14 | 42 | 48 |
| Completed years | 28 | 33 | 34 | 48 |
| Middle rank of five items | 7 | 10 | 11 | 48 |
| Difference after an adjustment | 1 | 1 | 6 | 48 |
| Removing two quantities | 39 | 31 | 47 | 48 |
| Weekday after an interval | 10 | 8 | 4 | 43 |

Nemotron solved 48 of 48 on the first two skills, 22 on middle ranks and 15 on adjusted differences. That makes 133 of 192, against 45 for the small core and 58 for the trained full-width variant. It also solved 48 inventory tasks and 9 of 43 weekdays. We use development for screening only.

## Locked comparison

The four selected skills are the first four rows above. A separate template per skill supplies 384 training problems, with 192 test problems per skill in a third template. Exclude repeated operand combinations between training and test. For ranking, exclude a repeated set of colors and target color. Keep the reserved test set out of weight selection.

Start identical copies of the compact core. Compare learning from the 120B teacher with learning from its own predictions, verified arithmetic and ordering labels, and the unmodified checkpoint. All fitted variants get the same prompts, optimizer settings, initialization and batch order. Use completed, nonempty responses from both models and keep wrong answers in the imitation arms. The teacher gets no answer key. Evaluate every test case regardless of the teacher's accuracy. Report the fraction of an actual positive teacher advantage recovered, along with gains and losses relative to the self-trained control. Report search, answer quality with missing evidence and language as separate checks.

## Why the Thinkingless result is relevant

[Ash’s announcement](https://x.com/Ash_Eriga/status/2136820864939147516) links to [Inkling 2 Mini Thinkingless](https://huggingface.co/Ash-Eriga/Inkling-2-Mini-Thinkingless/blob/96a512d68c85ebf5adeff07197b2cfc09f5cfb5d/README.md). The author describes a rank-one edit to five attention projections, leaving the expert weights in place. The model card reports a 35% reduction in generated tokens on GPQA at high effort. The combined high-effort count fell from 6.63M to 5.17M tokens, about 22%, with 310 versus 306 correct out of 373. Some lower effort settings lost accuracy. These are the author's results, without an independent replication here.

A targeted edit may help us reduce the cost of collecting long demonstrations or running a student. A shorter answer does not reduce the storage of the 26.4B model's parameters. For the present experiment we measure whether useful skills transfer across model sizes with short answers and a fixed generation budget.


## A path to a laptop

For the current trial we will merge the changes into the student's own attention weights. The compact core can be converted to GGUF and evaluated with [llama.cpp](https://github.com/ggml-org/llama.cpp), which supports Apple silicon. The deployment test is a separate pass on the converted model. An estimated file size alone does not demonstrate usable performance.

One future teacher is [Kimi K2 Thinking](https://huggingface.co/moonshotai/Kimi-K2-Thinking), whose card lists one trillion parameters, 32B active per token. At four bits per parameter the raw weight budget alone is about 500 GB before metadata, caches and runtime memory. We can separate teacher inference from student training. No trillion-parameter teacher has been run in this study, and we have commissioned no cloud compute.
