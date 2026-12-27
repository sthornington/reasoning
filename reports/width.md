# Dense compression and the research queue

At dispatch on Dec 27 at 03:11 UTC-05:00, **policy-cross-policy_1917_soft** was running or queued. The last dispatch had 44 completed steps, 51 eligible including the current step, and 301 waiting on prerequisites or retry. The GPU is shared serially with [routing experiments](reports/loop.md). Steps include preparation, fitting and evaluation. The next batch of five fresh tests replaces the preceding batch after it finishes.

## Does narrowing preserve previous successes?

Keep the trained routing model at one pass and physically remove feed-forward channels. For each target width compare four rankings with the same ridge reconstruction. Context reserves a quarter of the channels for the largest differences between decision-changing and decision-preserving activation changes. Energy uses mean square activity times output weight energy. Shuffled permutes the context scores before selection. Random chooses channels uniformly. All three matrices get smaller.

Each row requires an exported checkpoint, a separate reload and a parameter fingerprint check. Lost counts previously correct answers that became wrong against the corresponding parent. Other gains do not cancel them. Latency is the median of ten warm one-token queries. Memory is peak allocated GPU memory during the batched routing test.

| Model and seed | Params B | GB | Routes / 320 | Lost | Reason / 283 | Lost | Archive / 120 | Lost | ms | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Parent · 1917 | 3.222 | 6.444 | 272 | 0 | 141 | 0 | 108 | 0 | 42.8 | 6.71 |
| 2.63B selected · 1917 | 2.626 | 5.253 | 271 | 10 | 89 | 58 | 97 | 14 | 36.8 | 5.60 |
| 2.63B near uniform · 1917 | 2.626 | 5.253 | 268 | 9 | 87 | 60 | 102 | 8 | 36.9 | 5.54 |
| 2.63B final six · 1917 | 2.626 | 5.253 | 271 | 10 | 91 | 61 | 97 | 14 | 37.1 | 5.60 |
| 2.63B random six · 1917 | 2.626 | 5.253 | 273 | 9 | 78 | 72 | 102 | 8 | 36.3 | 5.60 |
| Ordinary correction · 1917 | 2.448 | 4.895 | 272 | 11 | 81 | 68 | 93 | 18 | 34.1 | 5.19 |
| Context · 5120 · 1917 | 2.448 | 4.895 | 272 | 11 | 73 | 77 | 93 | 18 | 34.8 | 5.20 |
| Energy · 5120 · 1917 | 2.448 | 4.895 | 268 | 12 | 80 | 68 | 94 | 17 | 34.6 | 5.20 |

Recovery uses the same 1,920 examples, batch order and query/value adapter rank. Keys use exact targets. Distillation puts half the loss on the same targets and half on the full output distribution of the 3.22B parent at temperature two. This isolates self-distillation during compression.

## Where does narrowing break subtraction?

### Does the choice of blocks matter at 2.63B?

These models have identical parameter counts. Selected keeps the six original blocks identified by the subtraction probe. Each row compares it with a different allocation. A gain means only the selected model succeeded. A loss means only the comparison model succeeded.

Hiking counts complete families out of 192. Tools counts individual grounded decisions on 120 archived cases. Teacher misses count how many of the 120B model’s 192 hiking successes the selected student lost. A gain in arithmetic cannot offset a tool regression.

| Seed | Comparison | Selected hiking | Other hiking | Hiking gained | Hiking lost | Tools gained | Tools lost | Teacher misses |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1917 | 2.63B near uniform | 117 | 53 | 69 | 5 | 6 | 11 | 75 |
| 1917 | 2.63B final six | 117 | 109 | 22 | 14 | 0 | 0 | 75 |
| 1917 | 2.63B random six | 117 | 86 | 47 | 16 | 4 | 9 | 75 |

Seed 1917 solved 38 of 48 two-step subtraction problems before narrowing and 4 after the context cut. The energy ranking at identical size solved 13 of 48. Of the 34 earlier successes lost to the context cut, 34 ended with a wrong integer. In 32 the first digit was wrong, including 19 with the last digit still right.

A shop sells notebooks on two days. Changing Tuesday’s sales by ten should affect the inventory after Tuesday and leave Monday’s balance unchanged. On 32 calibration families we temporarily replace one narrowed feed-forward output with the parent block’s output on the same input. We measure whether the correct tens digit gains ground over the other possible digit, subtracting the shift on the Monday controls. A larger positive change is better.

The six selected blocks are 25, 20, 21, 22, 24, 18, numbered from zero. The table tests all six together on 48 independent families. The parent column shows how much the margin changes with every original block restored. These are changes in logit differences under a fixed response prefix. They measure sensitivity to the changed digit. The free answers below test whether the model can actually calculate the result.

The random control shares 3 of the six selected blocks. Simply keeping the final six would share 5. Each comparison uses one fixed control set across seeds.

| Seed | Full parent | Selected six | Random six | Weakest six |
|---|---:|---:|---:|---:|
| 1917 | +6.993 | +6.525 | +2.324 | -1.888 |

A ridge fit on 128 separate families predicts the missing parent output from retained channels at the answer position. Only six down projections change, with no extra parameters. The control fits use the same number of observations. Each candidate is saved, reloaded and scored without access to its parent.

A second test keeps six original feed-forward blocks intact. Seventeen others keep 4,160 channels each and three keep 4,096. This uses exactly as many parameters as keeping 5,120 channels throughout. The final six blocks control for a simple preference for late layers. The local loader reads the individual widths from the checkpoint.

The new questions are about hiking distances. Each column requires both variants correct on 96 pairs. A stable family requires both Sunday answers to change correctly and both Saturday answers to stay correct. The test with changes of one kilometer probes transfer beyond the ten-unit changes used for discovery. Every response has a 12-token cap.

| Model | Ten · change | Ten · fixed | Ten · stable | One · change | One · fixed | One · stable |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 96 | 96 | 96 | 96 | 96 | 96 |
| Parent · 1917 | 89 | 96 | 89 | 77 | 96 | 77 |
| Narrowed · 1917 | 15 | 94 | 14 | 21 | 95 | 21 |
| Paired correction · 1917 | 26 | 93 | 25 | 34 | 94 | 34 |
| Ordinary correction · 1917 | 31 | 93 | 29 | 39 | 94 | 39 |
| Shuffled targets · 1917 | 5 | 93 | 5 | 4 | 93 | 4 |
| Random blocks · 1917 | 22 | 94 | 21 | 27 | 94 | 27 |
| Weakest blocks · 1917 | 17 | 92 | 15 | 24 | 94 | 24 |
| Keep selected six · 1917 | 0 | 91 | 0 | 0 | 94 | 0 |
| Keep final six · 1917 | 0 | 95 | 0 | 0 | 95 | 0 |
| Keep random six · 1917 | 2 | 96 | 2 | 1 | 94 | 1 |
| Keep weakest six · 1917 | 7 | 94 | 7 | 10 | 94 | 10 |
| 2.63B selected · 1917 | 57 | 94 | 55 | 63 | 95 | 62 |
| 2.63B near uniform · 1917 | 29 | 96 | 29 | 24 | 96 | 24 |
| 2.63B final six · 1917 | 51 | 93 | 48 | 62 | 95 | 61 |
| 2.63B random six · 1917 | 43 | 96 | 43 | 43 | 96 | 43 |

Gains and losses compare the first method with the second on 192 families. Each requires all four answers correct. Approximate 95% intervals resample whole families separately for the two change sizes. These exploratory comparisons share test data and have no multiple-comparison correction. When both models fail every case, resampling has no variation and cannot establish equivalence.

| Comparison | Gained | Lost | Net points | 95% interval |
|---|---:|---:|---:|---:|
| Paired vs narrowed · 1917 | 28 | 4 | +12.5 | +7.3 to +18.2 |
| Ordinary vs narrowed · 1917 | 37 | 4 | +17.2 | +10.9 to +23.4 |
| Paired vs random blocks · 1917 | 20 | 9 | +5.7 | +0.5 to +10.9 |
| Paired vs ordinary · 1917 | 11 | 20 | -4.7 | -10.4 to +1.0 |
| Keep selected vs narrowed · 1917 | 0 | 35 | -18.2 | -24.0 to -13.0 |
| Keep selected vs final six · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Keep selected vs random six · 1917 | 0 | 3 | -1.6 | -3.6 to +0.0 |
| 2.63B selected vs near uniform · 1917 | 69 | 5 | +33.3 | +26.0 to +40.6 |
| 2.63B selected vs final six · 1917 | 22 | 14 | +4.2 | -2.1 to +10.4 |
| 2.63B selected vs random six · 1917 | 47 | 16 | +16.1 | +8.3 to +24.0 |

### How much of the parent’s skill returned?

Rescued counts parent successes lost in the uniform cut and recovered by the edit. Broken counts parent successes that survived the cut but failed after the edit. Both use all four responses per hiking family. The last two columns repeat the internal notebook test on reloaded weights, showing the mean change from the uniform cut and the number of positive shifts among 48 families. A dash means no measurement is available for that model.

| Edit | Rescued | Broken | Signal change | Positive / 48 |
|---|---:|---:|---:|---:|
| Paired correction · 1917 | 26 / 132 | 4 / 34 | +2.732 | 40 |
| Ordinary correction · 1917 | 33 / 132 | 4 / 34 | +4.997 | 48 |
| Shuffled targets · 1917 | 2 / 132 | 28 / 34 | -1.845 | 13 |
| Random blocks · 1917 | 17 / 132 | 5 / 34 | +1.190 | 37 |
| Weakest blocks · 1917 | 8 / 132 | 4 / 34 | -0.118 | 20 |
| Keep selected six · 1917 | 0 / 132 | 34 / 34 | +2.383 | 38 |
| Keep final six · 1917 | 0 / 132 | 34 / 34 | +5.169 | 42 |
| Keep random six · 1917 | 2 / 132 | 33 / 34 | -0.892 | 19 |
| Keep weakest six · 1917 | 6 / 132 | 23 / 34 | -3.344 | 9 |
| 2.63B selected · 1917 | 77 / 132 | 3 / 34 | +6.525 | 47 |
| 2.63B near uniform · 1917 | 25 / 132 | 8 / 34 | +1.214 | 37 |
| 2.63B final six · 1917 | 74 / 132 | 3 / 34 | +6.992 | 48 |
| 2.63B random six · 1917 | 48 / 132 | 1 / 34 | +2.324 | 39 |

Here losses are individual successes of the uniformly narrowed context model that the edit breaks. Subtraction is a subset of the 283 prior questions. Smaller edits have 2,447,539,200 parameters. The 2.63B controls have 2,626,255,872 each. Near uniform allocates 5,856 channels to eighteen blocks and 5,888 to eight. Timing and memory use the same routing test as above.

| Model | Subtraction / 48 | All prior / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost | GB | ms | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Parent · 1917 | 38 | 141 | – | 108 | – | 272 | – | 6.444 | 42.8 | 6.71 |
| Narrowed · 1917 | 4 | 73 | 0 | 93 | 0 | 272 | 0 | 4.895 | 34.8 | 5.20 |
| Paired correction · 1917 | 10 | 78 | 6 | 92 | 1 | 271 | 2 | 4.895 | 34.5 | 5.19 |
| Ordinary correction · 1917 | 13 | 81 | 7 | 93 | 0 | 272 | 0 | 4.895 | 34.1 | 5.19 |
| Shuffled targets · 1917 | 1 | 67 | 9 | 92 | 2 | 271 | 3 | 4.895 | 34.0 | 5.19 |
| Random blocks · 1917 | 4 | 76 | 8 | 93 | 3 | 270 | 3 | 4.895 | 34.7 | 5.19 |
| Weakest blocks · 1917 | 5 | 72 | 5 | 90 | 7 | 270 | 4 | 4.895 | 35.1 | 5.19 |
| Keep selected six · 1917 | 17 | 86 | 21 | 87 | 11 | 264 | 12 | 4.895 | 34.4 | 5.27 |
| Keep final six · 1917 | 15 | 82 | 22 | 86 | 12 | 262 | 13 | 4.895 | 35.1 | 5.27 |
| Keep random six · 1917 | 4 | 76 | 23 | 92 | 7 | 269 | 11 | 4.895 | 34.7 | 5.27 |
| Keep weakest six · 1917 | 10 | 78 | 28 | 77 | 20 | 269 | 12 | 4.895 | 34.0 | 5.18 |
| 2.63B selected · 1917 | 18 | 89 | 10 | 97 | 0 | 271 | 2 | 5.253 | 36.8 | 5.60 |
| 2.63B near uniform · 1917 | 17 | 87 | 10 | 102 | 2 | 268 | 8 | 5.253 | 36.9 | 5.54 |
| 2.63B final six · 1917 | 20 | 91 | 11 | 97 | 0 | 271 | 2 | 5.253 | 37.1 | 5.60 |
| 2.63B random six · 1917 | 9 | 78 | 14 | 102 | 4 | 273 | 3 | 5.253 | 36.3 | 5.60 |

The teacher comparison here measures direct responses within 12 tokens. Each missed family was fully correct for the teacher.

| Model | Missed ten / 96 | Missed one / 96 |
|---|---:|---:|
| Parent · 1917 | 7 | 19 |
| Narrowed · 1917 | 82 | 75 |
| Paired correction · 1917 | 71 | 62 |
| Ordinary correction · 1917 | 67 | 57 |
| Shuffled targets · 1917 | 91 | 92 |
| Random blocks · 1917 | 75 | 69 |
| Weakest blocks · 1917 | 81 | 72 |
| Keep selected six · 1917 | 96 | 96 |
| Keep final six · 1917 | 96 | 96 |
| Keep random six · 1917 | 94 | 95 |
| Keep weakest six · 1917 | 89 | 86 |
| 2.63B selected · 1917 | 41 | 34 |
| 2.63B near uniform · 1917 | 67 | 72 |
| 2.63B final six · 1917 | 48 | 35 |
| 2.63B random six · 1917 | 53 | 53 |

### What did keeping six blocks cost elsewhere?

The uniform and protected exports have the same total size. We exchanged the six selected feed-forward modules between them, repeated the free-answer tests and verified both original fingerprints after undoing the swap. The 2.626B and 2.269B rows here use temporary models. Smaller means 4,160 channels in seventeen blocks and 4,096 in three.

Stable requires all four answers in a family. The final two columns count only questions asking for the distance left after both days. One day counts wrong answers matching subtraction of either day alone, with ties counted once. This output pattern cannot establish the internal calculation. This follow-up reuses the cases where we noticed the failure.

| Seed | Selected six | Other twenty | Params B | Stable / 192 | Both days correct / 384 | One day / 384 |
|---|---:|---:|---:|---:|---:|---:|
| 1917 | 5,120 | 5,120 | 2.448 | 35 | 127 | 18 |
| 1917 | 8,352 | 5,120 | 2.626 | 117 | 283 | 1 |
| 1917 | 5,120 | Smaller | 2.269 | 0 | 0 | 284 |
| 1917 | 8,352 | Smaller | 2.448 | 0 | 2 | 271 |

On seed 1917, rebuilding and independently loading the 2.63B selected model reproduced 768 of 768 responses from the temporary swap, including completion status.

## Fresh comparisons with the 120B teacher

Each round draws new balance, ordering, grid and evidence pairs. Both variants must be right. The target size and seed rotate. Prior development scores select the candidate with the highest worst relative score across the three tasks. Only the teacher’s previous results set the next difficulty. All models have the same 768-token limit, with all evidence supplied. Tool use is checked separately in the archive.

Original is the 3.22B parent. Student is the selected smaller checkpoint. Distilled uses a fresh set of completed teacher answers. Key uses exactly the same prompts with independent correct answers. The last column counts training examples. The tests are disjoint from training. Scores at different levels should be interpreted separately.

The first round depends on the recovery screens at width 5,120.
