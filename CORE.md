# Distilling a dense reasoning core

A guided 4% cut preserved short reasoning on a small development set. A 15.2% cut failed even after self-distillation. The larger model edits with Theta improved the probability of following the requested evidence, with no reduction in size.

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
