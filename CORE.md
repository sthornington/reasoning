# Distilling a dense reasoning core

The 3.22B model solves 199 of 256 short reasoning problems, compared with 214 for an equally trained full-width model. It uses 6.04% fewer weights. Both completed 126 of 128 supported searches. The smaller model still recalls facts. The [project objective](MISSION.md) values useful knowledge for reasoning and search.

See the [held-out results](reports/validation.md) for new prompts and separate checks of formatting and language. The [Theta experiments](THETA.md) cover the 8B model.

## The local candidate

The selected text model is in `.local/core/p8352/model`. It runs without the teacher or the editor. Its 3,221,978,112 parameters occupy 6,443,983,600 bytes of BF16 weights. The full-width control occupies 6,858,040,048 bytes at the same precision. All weights and individual predictions remain local. The research repository includes the code and summary tables.

```bash
./torch-run ask_core.py .local/core/p8352/model --demo
```

The most revealing comparison is against the same training at full width. The smaller model scored 199 of 256 on short reasoning against 214 at full width. It gained five cases and lost twenty. Both scored 128 of 128 on ordering. The whole gap came from arithmetic, with 71 versus 86 correct. Both completed the same 126 of 128 supported searches. The smaller model passed 239 four-way evidence cases against 247 for the trained full-width model, with all eight net losses in the train domain.

The [fresh results](reports/audit.md) compare the original model with the trained candidates. The paired version gained 101 complete evidence cases and lost eight relative to the original, a net gain of 36.3 percentage points. The 95% interval across cases is +29.7 to +43.4 points. Sixteen of its 17 failures came from the train-length questions. On those questions, removing evidence still often led it to give an unsupported answer.

The paired model solved all 128 ordering problems and 71 of 128 calculations. Its two errors on supported searches occurred after retrieval. Language loss rose 0.0601 nats per token relative to the original. The model passed all four checks for six more cases than the smaller model trained with varied order alone. The paired interval for this difference is −1.2 to +6.2 percentage points. This comparison does not establish an advantage from adding the generated pairs.

The model is a research prototype. Self-distillation fitted surviving feed-forward weights to the original 3B outputs. Later training used verified answers and generated pairs. The [Theta experiments](THETA.md) used a different model and their edits are absent from this checkpoint. The increased score on factual recall in the first split argues against treating this result as selective removal of knowledge.

## Why this attempt differs

The pilot estimated channel activity using only 1,024 tokens from repetitive prose. It then removed the same fraction in every feed-forward layer. The [pilot results](RESULTS.md) show that this impaired everyday tasks as well as factual recall.

For the new study the starting checkpoint is Ministral 3 3B Reasoning. The calibration mix includes natural passages, synthetic calculations, missing records, searches and answer formatting. The fitter records which feed-forward channels tend to be active together. When a group is removed, it can redirect the predictable part of its output through surviving channels. This is a direct weight edit with the intact parent providing the target.

## Evidence required

Check the file size and actual parameter count after reloading. Evaluate reasoning, use of supplied records, changed or missing evidence, external search and held-out language loss independently. The [research plan](PLAN.md) sets the thresholds for a larger study. No local test has yet established that factual memory can be separated cleanly from reasoning.

## A wider calibration set

The model saw 49,152 tokens of passages from the local corpus and 16,384 tokens of generated chat, including end markers and search examples. The [fitter](core_fit.py) uses the full feature cross-product matrix at each feed-forward output to fit a correction to surviving weights. It minimizes squared error against the unedited output with a ridge penalty scaled by each feature's energy.

These are single-seed screening measurements on 16 separate 256-token passage blocks. A full-width reconstruction reproduced every block loss exactly. The pilot used different evaluation passages. Compare only rows in this table.

| Remaining width | Selection | Refit | Text weights removed | Loss | Increase |
|---:|---|---|---:|---:|---:|
| 9,216 | Original | No | 0% | 2.479 | 0 |
| 8,928 | Activity | Yes | 2.01% | 2.507 | 0.028 |
| 8,640 | Activity | No | 4.03% | 2.529 | 0.050 |
| 8,640 | Activity | Yes | 4.03% | 2.532 | 0.053 |
| 8,640 | Random | Yes | 4.03% | 2.584 | 0.105 |
| 8,064 | Activity | Yes | 8.05% | 2.591 | 0.112 |
| 6,912 | Activity | Yes | 16.10% | 2.726 | 0.247 |

At 8,640 channels the activity ranking roughly halved the language penalty relative to random removal. The ridge correction added no measurable benefit at this width. The next test estimates how sensitive the parent's output probabilities are to each channel, separately for prose and chat. Language loss is only an initial screen.

## Selecting channels by what they change

We recorded squared sensitivity to each channel on prose and on chat. To estimate it, sample tokens from the parent’s output distribution, backpropagate the negative log probability, and multiply each hidden feature by the gradient at that feature. Accumulate the squares over token positions. The Fisher score adds the two distributions after normalizing each by the layer mean. The mixed score multiplies that result by the original activity score. This estimates local sensitivity. It cannot prove that a particular fact lives in a channel.

For each candidate the table reports correct counts on 32 development problems per group. Reasoning includes changing quantities and ordering relations. Paired evidence requires the original and changed answers to be correct. Search starts with a single event record. The model writes the query, a local index returns up to two further records and the model must compute the elapsed years. The supporting record has to be present for credit. All trials used the same prompt and batch order. Loss uses the development text above. Truncation counts unfinished calls across 224 scored prompts.

| Width | Selection | Refit penalty | Reason | Both versions | Missing | Query | Supported search | Recall | Truncated | Loss |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9,216 | Parent | — | 13 | 31 | 32 | 32 | 32 | 1 | 4 | 2.479 |
| 8,640 | Energy | 0.15 | 12 | 30 | 32 | 32 | 31 | 1 | 4 | 2.532 |
| 8,640 | Random | 0.15 | 8 | 32 | 31 | 32 | 31 | 2 | 3 | 2.584 |
| 8,640 | Fisher | 0.15 | 14 | 32 | 32 | 32 | 31 | 3 | 4 | 2.520 |
| 8,640 | Mix | 0.15 | 14 | 32 | 32 | 32 | 32 | 2 | 3 | 2.524 |
| 8,064 | Fisher | 0.15 | 12 | 32 | 32 | 32 | 32 | 4 | 7 | 2.579 |
| 8,064 | Mix | 0.15 | 8 | 31 | 32 | 32 | 32 | 1 | 3 | 2.570 |
| 6,912 | Fisher | 0.15 | 5 | 29 | 30 | 32 | 32 | 2 | 3 | 2.721 |
| 6,912 | Mix | 0.15 | 4 | 31 | 32 | 32 | 31 | 1 | 1 | 2.702 |
| 7,040 | Mix | none | 2 | 1 | 32 | 26 | 5 | 0 | 72 | 2.750 |
| 7,040 | Mix | 1.0 | 4 | 24 | 27 | 32 | 30 | 2 | 5 | 2.686 |

At 8,640 channels, both sensitivity rankings retained more reasoning than the random control. With 6,912 channels, the model could still retrieve records but had difficulty with self-contained tasks. Scores on simple search were close to the ceiling, while the closed-book questions were near the floor. Neither can establish selective forgetting. The sample is too small to resolve one-question differences.

**Scoring correction.** A preliminary version accepted just one word as a search key. It rejected useful queries such as a hall's full name. The revised protocol submits any completed query of up to six words to the index and separately prompts the model to use its general knowledge on recall. In the original 32 cases the parent's supported search went from 15 to 32 after the correction. All rows above were rerun under the revised protocol. The closed-book facts are short first-hop questions from the local MuSiQue data. Exact matching undercounts aliases.

## A smaller model that failed recovery

The [global fit](distill.py) reduced every feed-forward layer from 9,216 to 7,040 channels using mixed sensitivity and a ridge penalty of 0.15. It then adjusted the surviving output matrices for 64 AdamW steps on 131,072 tokens. The targets were the original model’s final hidden states and token distributions. The latter used 512 sampled positions per step. All rows below use the same standard PyTorch attention path. Small differences from the faster kernel runs above can change a greedy answer.

| 32 per group | Reason | Both versions | Correct abstention | Supported search | Passage loss |
|---|---:|---:|---:|---:|---:|
| Parent | 12 | 31 | 32 | 32 | 2.4780 |
| After slicing and ridge refit | 5 | 28 | 29 | 30 | 2.6847 |
| After global fit | 0 | 7 | 4 | 29 | 2.6789 |

The final checkpoint reloaded with identical tensors and test logits. It contains 2,907,601,920 text parameters in 5,815,231,208 bytes of BF16 weights. **Rejected for use.** Slightly better passage prediction hid a major regression in evidence handling. The next trial restricts the repair to small updates and teaches short verified answers. The [Theta study](THETA.md) tests a distinct intervention in the larger 8B model.

## Transfer from the dense 14B teacher

Of 1,280 generated exercises the teacher completed 1,179 with a literal match to the reference. That includes 347 of 384 arithmetic tasks, 223 of 256 ordering problems, 227 of 256 record questions, all 128 missing facts, 127 of 128 duration questions and 127 of 128 queries. The teacher had only the question and its included facts. The accepted answers are identical to the generator's labels. This tests selection by a teacher. It cannot isolate a benefit of the teacher's reasoning process over answer supervision.

The [repair](transfer.py) starts at width 8,352 with Fisher selection and ridge refitting on the 3B parent. It fits rank-eight updates on attention queries and values for one pass, supervising only the answer and stop token. The updates merge into the dense matrices. The parent, a random same-width cut and a cut without the additional examples are controls. We will use the 32-case development screen for candidate selection, then compare on separate templates.

The [held-out check](validation.py) covers 256 problems per group, with figures for arithmetic and ordering broken out. Evidence includes an original, a changed value and a missing record. Search gets the first record and must request the next. Also measure 128 separate formatting instructions and 64 text blocks. Short answers here have a closed thinking section. These are narrow tasks and do not measure unconstrained reasoning.

The first 8,352-channel cut has 3,221,978,112 text parameters, 6.04% below its parent. Without the extra examples it solved 10 of 32 reasoning tasks. Merging the full update raised this to 29 and kept both versions of all 32 supplied records correct. Correct abstentions fell from 32 to 24. **All eight new mistakes copied the number from the unrelated record when that record appeared first.** The generation contained an answer in every case.

The follow-up repeats the same training and varies the amount of the update merged into the original attention matrices. The four strengths are one quarter, one half, three quarters and full. The development screen requires at least 12 correct reasoning answers, 30 paired evidence successes, 31 abstentions, 31 supported searches, at most six truncated calls and passage loss at most 2.57801. Among passing candidates maximize the sum of the four counts, preferring the smaller edit for ties. This screen is separate from the stronger evidence needed to justify new hardware.

| Share of the update | Reason /32 | Both versions | Abstain | Supported search | Truncations /224 | Passage loss |
|---|---:|---:|---:|---:|---:|---:|
| Zero | 10 | 32 | 32 | 31 | 4 | 2.5467 |
| One quarter | 19 | 32 | 31 | 32 | 1 | 2.5464 |
| One half | 25 | 32 | 30 | 32 | 0 | 2.5455 |
| Three quarters | 28 | 32 | 28 | 32 | 0 | 2.5465 |
| Full | 29 | 32 | 24 | 32 | 0 | 2.5470 |

Only the quarter-strength merge passed the development screen. Our additional comparison varies the order of the factual statements in the record and missing-fact training questions, with the same number of examples, seed, optimizer and selection rule. The teacher verified the original order. This variation is an augmentation of those labels and tests the hypothesis suggested by the eight mistakes. We chose the comparison before scoring the transferred models on the separate templates.

## First independent reload

The smaller text-only model exported with all tensors and check logits intact. Its BF16 weight file is 6,443,983,600 bytes. A new process loaded that file without the teacher or Theta. On the [separate tasks](reports/validation.md) it scored 146 against the parent's 133 of 256 on reasoning. The paired difference was +5.1 percentage points, with a 95% bootstrap interval of +0.4 to +9.8 across these problems. The figures describe one seed and just two templates. Gains include better formatting.

**Rejected for use.** Correct abstention fell from 155 to 27 of 256. All 229 incorrect answers used the unrelated number. Without transfer, the same cut had scored 47 on abstention. Supplies and substitutions were nearly perfect in all three conditions. A high score for using available records hides how often this model answers from an irrelevant one.

At the same width, the random cut scored 45 on reasoning against 91 for the Fisher cut before transfer. Its language loss rose by 0.1453 nats per token compared with 0.0559 for Fisher. Random removal preserved more abstentions, 77 versus 47. Neither was a general solution. Both received the same ridge refit. Only the selected Fisher variants received answer training. The experiment does not compare two equally trained pruning methods.

## Repairing the entity link

We added 384 pairs of generated prompts to the verified examples with reordered records. One name changes between the members of each pair. Every number and the order of the statements stay fixed. A number is correct on one prompt and UNKNOWN is correct on the other. These labels come from the generator, outside the teacher's verified set. We will check half, three-quarter and full updates under the same development rules. Any comparisons on the tasks that exposed the decoy problem are now exploratory for this repair.

The reordered control without the 384 pairs passed development at all four strengths. It selected the full merge, with 30 of 32 reasoning answers, 32 paired supplied records, 31 correct abstentions, 32 supported searches and language loss 2.5469. The quarter-strength version scored 19, 32, 31 and 32. Because selection changed the merge strength too, comparing the selected versions measures the combined pipeline.

The paired repair trained for one pass over 1,947 examples (1,946 distinct prompts, with one repeated ordering exercise) and selected the full merge. At half, three-quarter and full strength it scored 27, 30 and 31 on development reasoning and a perfect 32 at each strength on both supplied versions, abstention and supported search. Full-strength passage loss was 2.5491. Additional training changes both the content and number of examples. The comparison cannot isolate which difference drove a gain.

## Fresh confirmation protocol

The [fresh evidence check](reports/audit.md) compares the original 3B model and the selected reordered and paired variants after export. The [confirmation set](audit.py) has 256 cases in four new domains with four prompts per case. It changes a number, changes the entity associated with that number, or removes the entire supporting record while leaving another number visible. We give joint credit only when all four responses are correct. Another 256 short calculations and ordering questions, 128 searches in a new collection, repeated instruction formats and 64 further prose blocks check for damage elsewhere. These are synthetic problems with related skills and new wording. The common development screen and one seed limit generalization.

## Changing a fact outside the weights

We ran the quarter-strength model in a fresh process with three lines of text in a local full-text index. The question asks how much time elapsed between construction of a sailboat and its winning the fictional Pelora prize. The first lookup finds the 1984 victory. The model requests Mavino, the name of the winning boat. Another boat's 1969 construction date is in the archive.

| External entry for Mavino | Model's second query | Answer |
|---|---|---|
| Built in 1953 | Mavino | 31 |
| Built in 1963 | Mavino | 21 |
| Removed | Mavino | UNKNOWN |

The same weights produced all three answers. The final paired repair also produced the same three queries and answers when we ran the standalone demo again. The text index excluded the other boat from the returned evidence. This example demonstrates the interface. The missing-record test is harder because it places a tempting wrong answer directly in the prompt. Reproduce the example with [the local runner](README.md#test-a-separate-archive).

## What changed after varying the records?

On the [first split](reports/validation.md), the reordered variant scored 192 of 256 on reasoning and 248 of 256 on supported search. It abstained correctly in 69 ship cases, compared with 155 for the intact 3B model. The paired repair reached 217 on reasoning, 250 on supported search and 256 on abstention. It retrieved every second record. All demonstrations used distinct questions from the evaluation, but the choice to add paired examples was motivated by these errors. These scores cannot independently validate that repair.

The [fresh check](reports/audit.md) uses new domains. The reordered model passed all four evidence variants in 233 cases compared with 146 for the parent. It gained 92 and lost five. Reasoning rose from 117 to 202. This result can coexist with a poor score on ship records. The response to missing evidence varies across templates.

A new full-width control gets the same 1,947 training examples as the paired repair. Both use rank-eight updates with the same seed, optimizer and full merge. This comparison separates the cost of the cut from the benefit of additional practice.

## Decision after the matched control

At full width the matched model reached 249 of 256 on the initial reasoning set versus 217 for the smaller model. On the fresh set it scored 214 versus 199. The smaller model retained 93.0% of the full-width reasoning score on the fresh templates. The paired difference was −5.9 percentage points with a 95% interval from −9.8 to −2.3. In contrast, both models got all original and changed evidence values correct on both sets, and fresh supported search was identical. Normalized factual recall on the initial split was 39 for the smaller model, 42 for the trained full-width model and 23 for the initial model. This low-scoring set does not establish that any facts disappeared.

**Use the paired 3.22B export for research and the 3.43B trained export as its comparison.** The latter is at `.local/core/p9216/model`. The small model saves 414,056,448 bytes at the same precision. With room for either model, the trained full-width one has stronger short arithmetic performance. Both still make mistakes. No speedup is inferred from parameter count.

**Keep the work on the GB10.** The 6.04% cut falls short of the 15% target. The matched reasoning score also misses the proposed 95% retention threshold. Only one training seed was evaluated. A larger teacher verified the extra exercises, and the generated labels would have been available without it. We have yet to show a unique benefit from the larger teacher or to extract a better core from a larger dense parent at fixed size. There is no basis here for buying a larger machine or renting a GPU cluster.

The next useful experiment is to compare two equally sized cuts. Protect features sensitive to multi-step arithmetic in one and retain the general sensitivity ranking in the other. Keep the examples, fitting budget and widths fixed, isolate the effect of teacher filtering, and repeat on fresh problems across multiple seeds. An improvement on the same templates alone would be weak evidence of broader transfer.
