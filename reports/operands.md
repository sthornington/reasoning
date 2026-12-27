# Can the student tell which quantities matter?

An earlier [six-block transfer](reports/width.md) strengthened the signal for a correct tens digit but recovered only 13 of 192 arithmetic families, compared with 77 for the donor. This test asks whether a model can use two amounts together and ignore either one when the instruction changes.

## Free responses

Each setting has 48 new families. In each family the quantities stay fixed across three instructions. Use the first amount, use the second, or use both. One amount then changes by one or ten. The model answers each of the six questions separately, with a 12-token limit and no tools. All six must pass to score the family.

Use and Ignore require both answers right when the changed amount is relevant or irrelevant to a one-amount instruction. One requires all four such answers. Both requires both answers to the two-amount instruction. Miss counts successes of the 120B teacher lost by each student. Shortcut counts answers equal to a single subtraction among 96 questions requiring two. Extra counts answers matching both subtractions among 192 questions requiring only one. Cut off counts unfinished responses out of 288.

### A museum lends paintings

Each named column counts pairs where only that destination or item applies. A pair passes only if both answers are correct.

| Model | Oslo | Lima | Use | Ignore | One | Both | All | Miss one | Miss both | Miss all | Shortcut | Extra | Cut off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 48 | 48 | 48 | 48 | 48 | 48 | 48 | – | – | – | 0 | 0 | 0 |
| 3.22B parent · 1917 | 2 | 0 | 1 | 1 | 0 | 36 | 0 | 48 | 12 | 48 | 0 | 110 | 0 |
| 2.45B conditional · 1917 | 47 | 0 | 23 | 24 | 0 | 23 | 0 | 48 | 25 | 48 | 0 | 12 | 0 |
| Mapped, teacher · 1917 | 47 | 0 | 23 | 24 | 0 | 25 | 0 | 48 | 23 | 48 | 0 | 7 | 0 |
| Mapped, shuffled · 1917 | 47 | 0 | 23 | 24 | 0 | 25 | 0 | 48 | 23 | 48 | 0 | 5 | 0 |
| Mapped, keys · 1917 | 47 | 1 | 24 | 24 | 1 | 23 | 1 | 47 | 25 | 47 | 0 | 2 | 0 |
| Late, teacher · 1917 | 47 | 0 | 23 | 24 | 0 | 30 | 0 | 48 | 18 | 48 | 0 | 23 | 0 |
| Random, teacher · 1917 | 48 | 0 | 24 | 24 | 0 | 29 | 0 | 48 | 19 | 48 | 0 | 7 | 0 |

Gains and losses compare the mapped, teacher-trained edit with each listed model. The paired intervals resample whole families. Overlap with zero gives no evidence of equivalence.

| Comparison | Gained | Lost | Net points | 95% interval |
|---|---:|---:|---:|---:|
| Both vs 3.22B parent · 1917 | 2 | 13 | -22.9 | -37.5 to -8.3 |
| All vs 3.22B parent · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Both vs 2.45B conditional · 1917 | 3 | 1 | +4.2 | -4.2 to +12.5 |
| All vs 2.45B conditional · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Both vs Mapped, shuffled · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| All vs Mapped, shuffled · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Both vs Mapped, keys · 1917 | 3 | 1 | +4.2 | -4.2 to +12.5 |
| All vs Mapped, keys · 1917 | 0 | 1 | -2.1 | -6.2 to +0.0 |
| Both vs Late, teacher · 1917 | 2 | 7 | -10.4 | -22.9 to +2.1 |
| All vs Late, teacher · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Both vs Random, teacher · 1917 | 0 | 4 | -8.3 | -16.7 to -2.1 |
| All vs Random, teacher · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |

### A purchase stated before the prices

Each named column counts pairs where only that destination or item applies. A pair passes only if both answers are correct.

| Model | Gloves | Hat | Use | Ignore | One | Both | All | Miss one | Miss both | Miss all | Shortcut | Extra | Cut off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 0 | 4 | 1 | 3 | 0 | 48 | 0 | – | – | – | 0 | 164 | 0 |
| 3.22B parent · 1917 | 0 | 0 | 0 | 0 | 0 | 40 | 0 | 0 | 8 | 0 | 0 | 134 | 0 |
| 2.45B conditional · 1917 | 1 | 36 | 19 | 18 | 0 | 14 | 0 | 0 | 34 | 0 | 0 | 0 | 0 |
| Mapped, teacher · 1917 | 1 | 38 | 21 | 18 | 0 | 12 | 0 | 0 | 36 | 0 | 0 | 0 | 0 |
| Mapped, shuffled · 1917 | 1 | 37 | 20 | 18 | 0 | 15 | 0 | 0 | 33 | 0 | 0 | 0 | 0 |
| Mapped, keys · 1917 | 1 | 36 | 19 | 18 | 0 | 13 | 0 | 0 | 35 | 0 | 0 | 0 | 0 |
| Late, teacher · 1917 | 2 | 32 | 19 | 15 | 0 | 14 | 0 | 0 | 34 | 0 | 0 | 0 | 0 |
| Random, teacher · 1917 | 1 | 35 | 18 | 18 | 0 | 14 | 0 | 0 | 34 | 0 | 0 | 0 | 0 |

Gains and losses compare the mapped, teacher-trained edit with each listed model. The paired intervals resample whole families. Overlap with zero gives no evidence of equivalence.

| Comparison | Gained | Lost | Net points | 95% interval |
|---|---:|---:|---:|---:|
| Both vs 3.22B parent · 1917 | 1 | 29 | -58.3 | -72.9 to -43.8 |
| All vs 3.22B parent · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Both vs 2.45B conditional · 1917 | 1 | 3 | -4.2 | -12.5 to +4.2 |
| All vs 2.45B conditional · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Both vs Mapped, shuffled · 1917 | 0 | 3 | -6.2 | -14.6 to +0.0 |
| All vs Mapped, shuffled · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Both vs Mapped, keys · 1917 | 1 | 2 | -2.1 | -8.3 to +4.2 |
| All vs Mapped, keys · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Both vs Late, teacher · 1917 | 1 | 3 | -4.2 | -12.5 to +4.2 |
| All vs Late, teacher · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Both vs Random, teacher · 1917 | 0 | 2 | -4.2 | -10.4 to +0.0 |
| All vs Random, teacher · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |

## Which city did the answer follow?

We saw a large difference between one-city requests. On 16 reused museum families, we independently reverse city order, swap which city receives each amount and change which city is selected. The quantities and correct answers remain exactly checkable.

First and Second count correct answers by position of the requested city. Switch counts pairs correct for both choices. Stable requires every version of a family. The final columns hold the requested city fixed across an order reversal. Follow first counts pairs where both answers match using whichever amount appears first. Follow name requires both answers correct for the named city. These are behavioral patterns.

| Model | First / 128 | Second / 128 | Switch / 128 | Stable / 16 | Follow first / 128 | Follow name / 128 |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 128 | 128 | 128 | 16 | 0 | 128 |
| 3.22B parent · 1917 | 6 | 0 | 0 | 0 | 0 | 0 |
| 2.45B conditional · 1917 | 119 | 7 | 5 | 0 | 3 | 7 |
| Mapped, teacher · 1917 | 119 | 9 | 6 | 0 | 2 | 9 |
| Mapped, shuffled · 1917 | 119 | 9 | 6 | 0 | 2 | 9 |
| Mapped, keys · 1917 | 118 | 12 | 8 | 0 | 2 | 12 |
| Late, teacher · 1917 | 119 | 6 | 4 | 0 | 4 | 6 |
| Random, teacher · 1917 | 120 | 8 | 5 | 0 | 3 | 8 |

What happened on the 128 second-city requests? We classify the number returned by the calculation it matches. An unrelated number cannot tell us which amount the model chose internally.

| Model | Correct | First city | Both cities | Neither | Other integer | Other or cut off |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 128 | 0 | 0 | 0 | 0 | 0 |
| 3.22B parent · 1917 | 0 | 0 | 92 | 0 | 36 | 0 |
| 2.45B conditional · 1917 | 7 | 5 | 14 | 0 | 102 | 0 |
| Mapped, teacher · 1917 | 9 | 4 | 13 | 0 | 102 | 0 |
| Mapped, shuffled · 1917 | 9 | 4 | 12 | 0 | 103 | 0 |
| Mapped, keys · 1917 | 12 | 5 | 2 | 0 | 109 | 0 |
| Late, teacher · 1917 | 6 | 6 | 25 | 0 | 91 | 0 |
| Random, teacher · 1917 | 8 | 5 | 9 | 0 | 106 | 0 |

## Does wording or time to think change the result?

This diagnostic was added after the teacher failed every complete shopping family. It reuses a stratified subset of the problems. In the shopping comparison we vary three things independently. We replace an explicit exclusion with “only”, reverse the order of the prices and move the purchase statement to the end of the setup. Prices and answers stay fixed. The first change also removes a mention of the unpurchased item.

Each column from 000 to 111 counts how many of 16 families pass all four single-purchase questions. The three digits refer to the changes above in order. Stable requires success across all eight versions. Effects are changes in percentage points, averaged over the four matched settings of the other two factors.

| Model | Stable | Only | Price order | Purchase last | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 0 | -25.0 | +0.0 | +75.0 | 0 | 16 | 0 | 16 | 0 | 8 | 0 | 8 |

We also rerun eight complete families per setting with the original wording. This comparison changes the reasoning mode and raises the cap from 12 to 768 tokens. One, Both and All count families out of eight. Miss counts complete successes of the deliberating teacher that the deliberating student lost. Cut off is out of 48 generations. Mean tokens includes any deliberation.

| Model and setting | One 12 | Both 12 | All 12 | One 768 | Both 768 | All 768 | Miss | Cut off | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher · Museum | 8 | 8 | 8 | 8 | 8 | 8 | – | 0 | 79.9 |
| 120B teacher · Shopping | 0 | 8 | 0 | 8 | 8 | 8 | – | 0 | 76.6 |

## Which earlier successes were lost?

These checks reuse development items. Every lost count is relative to the original 2.45B Conditional export. Memory is peak allocated GPU memory during routing. Latency is median single-token routing time.

| Model | Hiking / 192 | Lost | Reason / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost | Params B | GB | GiB | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.45B conditional · 1917 | 77 | 0 | 103 | 0 | 89 | 0 | 271 | 0 | 2.448 | 4.895 | 5.19 | 34.7 |
| Mapped, teacher · 1917 | 86 | 1 | 101 | 3 | 86 | 3 | 271 | 1 | 2.448 | 4.895 | 5.19 | 35.5 |
| Mapped, shuffled · 1917 | 83 | 2 | 99 | 5 | 86 | 3 | 271 | 1 | 2.448 | 4.895 | 5.19 | 34.6 |
| Mapped, keys · 1917 | 39 | 38 | 101 | 7 | 86 | 3 | 271 | 1 | 2.448 | 4.895 | 5.19 | 34.9 |
| Late, teacher · 1917 | 93 | 3 | 104 | 3 | 89 | 0 | 271 | 0 | 2.448 | 4.895 | 5.19 | 34.6 |
| Random, teacher · 1917 | 107 | 0 | 103 | 3 | 86 | 3 | 270 | 1 | 2.448 | 4.895 | 5.19 | 34.5 |

Hiking gains and losses compare the mapped teacher edit with the model named in the row. Intervals resample whole families within each size of change. A small difference can be consistent with no improvement.

| Comparison | Gained | Lost | Net points | 95% interval |
|---|---:|---:|---:|---:|
| Teacher vs 2.45B conditional · 1917 | 10 | 1 | +4.7 | +1.6 to +8.3 |
| Teacher vs Mapped, shuffled · 1917 | 3 | 0 | +1.6 | +0.0 to +3.6 |
| Teacher vs Mapped, keys · 1917 | 47 | 0 | +24.5 | +18.8 to +30.7 |
| Teacher vs Late, teacher · 1917 | 7 | 14 | -3.6 | -8.3 to +0.5 |
| Teacher vs Random, teacher · 1917 | 0 | 21 | -10.9 | -15.6 to -6.8 |

## Where does the compressed model lose the computation?

We substitute one feed-forward output at a time from the 3.22B parent into the 2.45B Conditional model. Each answer is scored by the log probability of generating its two digits after a space, with the first digit given when scoring the second. We take the lowest of the six scores per family. On 16 discovery families we select the six blocks that improve the average of these minima most. The first seed fixes the sites for both seeds.

We check joint effects on 32 different families and require a temporary physical weight exchange to reproduce the measured activation substitution. We verify that both complete networks return to their original fingerprints. The larger feed-forward modules are used only during this test.

Insertion gives the change in the worst answer’s log probability after substituting all six parent blocks into the student. Removal gives the loss from the reverse exchange. The final columns show mean changes after insertion across each type of instruction. Values are in natural log units. Intervals resample the 32 replication families 2,000 times.

| Group | Blocks | Insertion (95%) | Removal (95%) | Use | Ignore | Both |
|---|---|---:|---:|---:|---:|---:|
| Selected · 1917 | 3, 5, 4, 10, 1, 15 | +1.27 (+0.57 to +1.91) | +1.42 (+1.16 to +1.69) | +1.18 | +1.20 | -0.01 |
| Late · 1917 | 20, 21, 22, 23, 24, 25 | -0.49 (-0.93 to -0.02) | -1.02 (-1.44 to -0.56) | -0.36 | -0.71 | +0.45 |
| Random · 1917 | 14, 18, 11, 22, 8, 1 | -3.59 (-4.24 to -2.86) | -2.12 (-2.58 to -1.64) | -3.76 | -3.43 | +0.22 |
| Lowest · 1917 | 13, 11, 17, 9, 2, 14 | -5.37 (-6.01 to -4.72) | -5.06 (-5.67 to -4.43) | -5.83 | -5.53 | +0.01 |

## Did the merged weights reproduce the improvement?

We repeat the digit measurement on the same 32 replication families after training. These changes compare each independently reloaded model with the original 2.45B student. Each export uses its own 26 narrow feed-forward blocks. A gain on this reused probe is useful only if it carries over to the free responses above.

| Edit | Worst answer (95%) | Use | Ignore | Both |
|---|---:|---:|---:|---:|
| Mapped, teacher · 1917 | +0.71 (+0.57 to +0.84) | +0.32 | +0.38 | +0.19 |
| Mapped, shuffled · 1917 | +0.80 (+0.64 to +0.97) | +0.45 | +0.50 | +0.18 |
| Mapped, keys · 1917 | +2.41 (+1.95 to +2.87) | +2.02 | +2.26 | +0.18 |
| Late, teacher · 1917 | -0.25 (-0.38 to -0.12) | -0.28 | -0.42 | +0.22 |
| Random, teacher · 1917 | +0.36 (+0.24 to +0.49) | -0.13 | -0.15 | +0.36 |

## What can the 120B teacher teach at those sites?

Each run starts from the same smaller model and fits rank-eight changes to six feed-forward output projections on 384 training prompts, then merges them. These are 393,216 trainable parameters. Each exported model must match the original parameter count and file size. We check the source after undoing the merge. The reloaded export must reproduce the merged model’s replication scores before free evaluation.

Every run uses the same exact response loss. An additional loss matches digit probabilities at temperature two, weighted by one quarter after scaling by temperature squared. The selected blocks receive the teacher’s probabilities, the same probabilities shuffled among examples with the same correct digit at that position, or exact digit targets. Late and random controls receive the teacher’s probabilities at six other chosen blocks. The comparison with shuffled targets tests whether the individual teacher predictions help. All intervals are exploratory.

These training diagnostics restrict the choice to ten digits. Mass is the probability of those ten tokens together. Share is the probability of the correct digit after normalizing over the ten. The units prompt supplies the correct first digit. All free evaluations withhold both digits.

| Position | Top digit correct | Mass | Correct share |
|---|---:|---:|---:|
| Tens | 384 / 384 | 100.00% | 98.53% |
| Units with correct tens digit supplied | 384 / 384 | 100.00% | 99.90% |
