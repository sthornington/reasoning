# Can attention edits help a small model use the right amount?

We start from the [2.45B Conditional model](reports/width.md). Each problem names two people and their requested amounts. The model must pick the right amount or subtract it from a total. For each numerical family we vary who is mentioned first, which request is selected, an irrelevant person’s name and which calculation is needed. All sixteen prompts are answered independently. The direct answer limit is twelve tokens, without tools.

Each setting has 32 new families. First and second refer to the position of the person whose amount matters. Each position requires four correct answers. Read and Subtract require eight correct answers each. All requires both. Miss counts successes of the 120B teacher that a student loses. Changes count answers that differ or are missing when only the irrelevant name changes, out of 128 pairs per task. Cut off counts unfinished answers out of 512.

### Ticket requests

| Model | Read first | Read second | Subtract first | Subtract second | Read | Subtract | All | Miss read | Miss subtract | Miss all | Read changes | Subtract changes | Cut off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 32 | 32 | 29 | 31 | 32 | 28 | 28 | – | – | – | 0 | 4 | 0 |
| 2.45B source · 1917 | 23 | 17 | 25 | 25 | 15 | 20 | 5 | 17 | 12 | 24 | 24 | 11 | 0 |
| Selected heads · 1917 | 31 | 31 | 18 | 30 | 30 | 18 | 16 | 2 | 13 | 14 | 2 | 13 | 0 |
| Arithmetic projection · 1917 | 31 | 32 | 21 | 30 | 31 | 21 | 20 | 1 | 10 | 10 | 1 | 11 | 0 |
| Half step · 1917 | 31 | 24 | 26 | 31 | 24 | 26 | 18 | 8 | 6 | 11 | 9 | 5 | 0 |
| Permuted projection · 1917 | 31 | 31 | 16 | 30 | 30 | 16 | 14 | 2 | 14 | 15 | 2 | 17 | 0 |
| Low sensitivity · 1917 | 31 | 4 | 17 | 21 | 4 | 12 | 3 | 28 | 17 | 25 | 28 | 14 | 0 |
| Low sensitivity + refit · 1917 | 31 | 30 | 26 | 10 | 29 | 7 | 6 | 3 | 22 | 23 | 3 | 16 | 0 |

Gains and losses compare each edit with the unedited 2.45B source. Intervals resample whole families and do not adjust for multiple comparisons. Zero observed change cannot establish equivalence.

| Edit and outcome | Gained | Lost | Net points | 95% interval |
|---|---:|---:|---:|---:|
| Selected heads · 1917 · read | 15 | 0 | +46.9 | +31.2 to +62.5 |
| Selected heads · 1917 · subtract | 4 | 6 | -6.2 | -25.0 to +12.5 |
| Selected heads · 1917 · all | 12 | 1 | +34.4 | +15.6 to +53.1 |
| Arithmetic projection · 1917 · read | 16 | 0 | +50.0 | +31.2 to +65.6 |
| Arithmetic projection · 1917 · subtract | 6 | 5 | +3.1 | -15.6 to +25.0 |
| Arithmetic projection · 1917 · all | 15 | 0 | +46.9 | +31.2 to +62.5 |
| Half step · 1917 · read | 9 | 0 | +28.1 | +12.5 to +43.8 |
| Half step · 1917 · subtract | 7 | 1 | +18.8 | +3.1 to +34.4 |
| Half step · 1917 · all | 13 | 0 | +40.6 | +25.0 to +56.2 |
| Permuted projection · 1917 · read | 15 | 0 | +46.9 | +31.2 to +62.5 |
| Permuted projection · 1917 · subtract | 4 | 8 | -12.5 | -34.4 to +9.4 |
| Permuted projection · 1917 · all | 11 | 2 | +28.1 | +9.4 to +46.9 |
| Low sensitivity · 1917 · read | 2 | 13 | -34.4 | -56.2 to -12.5 |
| Low sensitivity · 1917 · subtract | 4 | 12 | -25.0 | -46.9 to -3.1 |
| Low sensitivity · 1917 · all | 3 | 5 | -6.2 | -21.9 to +9.4 |
| Low sensitivity + refit · 1917 · read | 14 | 0 | +43.8 | +28.1 to +62.5 |
| Low sensitivity + refit · 1917 · subtract | 1 | 14 | -40.6 | -59.4 to -21.9 |
| Low sensitivity + refit · 1917 · all | 5 | 4 | +3.1 | -15.6 to +21.9 |

### Supplier budgets

| Model | Read first | Read second | Subtract first | Subtract second | Read | Subtract | All | Miss read | Miss subtract | Miss all | Read changes | Subtract changes | Cut off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 31 | 25 | 25 | 27 | 24 | 23 | 19 | – | – | – | 8 | 12 | 0 |
| 2.45B source · 1917 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 24 | 23 | 19 | 46 | 99 | 0 |
| Selected heads · 1917 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 24 | 23 | 19 | 41 | 77 | 0 |
| Arithmetic projection · 1917 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 24 | 23 | 19 | 52 | 92 | 0 |
| Half step · 1917 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 24 | 23 | 19 | 53 | 91 | 0 |
| Permuted projection · 1917 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 24 | 23 | 19 | 36 | 81 | 0 |
| Low sensitivity · 1917 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 24 | 23 | 19 | 0 | 34 | 0 |
| Low sensitivity + refit · 1917 | 0 | 0 | 27 | 0 | 0 | 0 | 0 | 24 | 23 | 19 | 0 | 13 | 0 |

Gains and losses compare each edit with the unedited 2.45B source. Intervals resample whole families and do not adjust for multiple comparisons. Zero observed change cannot establish equivalence.

| Edit and outcome | Gained | Lost | Net points | 95% interval |
|---|---:|---:|---:|---:|
| Selected heads · 1917 · read | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Selected heads · 1917 · subtract | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Selected heads · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Arithmetic projection · 1917 · read | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Arithmetic projection · 1917 · subtract | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Arithmetic projection · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Half step · 1917 · read | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Half step · 1917 · subtract | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Half step · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Permuted projection · 1917 · read | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Permuted projection · 1917 · subtract | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Permuted projection · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Low sensitivity · 1917 · read | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Low sensitivity · 1917 · subtract | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Low sensitivity · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Low sensitivity + refit · 1917 · read | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Low sensitivity + refit · 1917 · subtract | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Low sensitivity + refit · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |

## Can it switch between one booking and both?

This independent check was specified after the ticket and hiking results. On a ferry, we vary team order, change one team’s request, and approve the first team, the second team or both. We use 48 new families with new team names and number triples absent from the intervention data. First, Second and Both each require four correct answers. Single requires all eight one-team variants. All requires all twelve answers. Miss counts families the 120B teacher solves and the student loses. Each answer gets the same twelve-token limit.

| Model | First | Second | Single | Both | All | Miss single | Miss both | Miss all | Cut off / 576 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 48 | 47 | 47 | 48 | 47 | – | – | – | 0 |
| 2.45B source · 1917 | 37 | 1 | 1 | 8 | 0 | 46 | 40 | 47 | 0 |
| Selected heads · 1917 | 37 | 36 | 31 | 5 | 4 | 16 | 43 | 43 | 0 |
| Arithmetic projection · 1917 | 37 | 21 | 20 | 9 | 3 | 27 | 39 | 44 | 0 |
| Half step · 1917 | 37 | 23 | 20 | 9 | 4 | 27 | 39 | 43 | 0 |
| Permuted projection · 1917 | 33 | 35 | 28 | 4 | 3 | 19 | 44 | 44 | 0 |
| Low sensitivity · 1917 | 30 | 11 | 11 | 3 | 1 | 36 | 45 | 46 | 0 |
| Low sensitivity + refit · 1917 | 30 | 0 | 0 | 22 | 0 | 47 | 26 | 47 | 0 |

Each change is relative to the same seed’s unedited 2.45B model. The exploratory intervals resample entire families.

| Edit and outcome | Gained | Lost | Net points | 95% interval |
|---|---:|---:|---:|---:|
| Selected heads · 1917 · single | 30 | 0 | +62.5 | +47.9 to +77.1 |
| Selected heads · 1917 · both | 3 | 6 | -6.2 | -18.8 to +6.2 |
| Selected heads · 1917 · all | 4 | 0 | +8.3 | +2.1 to +16.7 |
| Arithmetic projection · 1917 · single | 19 | 0 | +39.6 | +25.0 to +54.2 |
| Arithmetic projection · 1917 · both | 2 | 1 | +2.1 | -4.2 to +10.4 |
| Arithmetic projection · 1917 · all | 3 | 0 | +6.2 | +0.0 to +14.6 |
| Half step · 1917 · single | 19 | 0 | +39.6 | +25.0 to +54.2 |
| Half step · 1917 · both | 2 | 1 | +2.1 | -4.2 to +10.4 |
| Half step · 1917 · all | 4 | 0 | +8.3 | +2.1 to +16.7 |
| Permuted projection · 1917 · single | 27 | 0 | +56.2 | +41.7 to +70.8 |
| Permuted projection · 1917 · both | 2 | 6 | -8.3 | -20.8 to +2.1 |
| Permuted projection · 1917 · all | 3 | 0 | +6.2 | +0.0 to +14.6 |
| Low sensitivity · 1917 · single | 11 | 1 | +20.8 | +8.3 to +33.3 |
| Low sensitivity · 1917 · both | 2 | 7 | -10.4 | -22.9 to +2.1 |
| Low sensitivity · 1917 · all | 1 | 0 | +2.1 | +0.0 to +6.2 |
| Low sensitivity + refit · 1917 · single | 0 | 1 | -2.1 | -6.2 to +0.0 |
| Low sensitivity + refit · 1917 · both | 16 | 2 | +29.2 | +14.6 to +45.8 |
| Low sensitivity + refit · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |

## Did the edits preserve earlier successes?

These are reused development cases. Lost counts successes of the 2.45B model that the edit loses. Gains on other items do not cancel these losses. GB counts exported weight bytes in decimal units. GiB measures peak GPU allocation on the routing test. Time is median one-token routing latency.

| Model | Params B | GB | GiB | ms | Hiking / 192 | Lost | Reason / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.45B source · 1917 | 2.448 | 4.895 | 5.19 | 34.7 | 77 | 0 | 103 | 0 | 89 | 0 | 271 | 0 |
| Selected heads · 1917 | 2.448 | 4.895 | 5.19 | 34.4 | 0 | 77 | 94 | 22 | 84 | 6 | 260 | 13 |
| Arithmetic projection · 1917 | 2.448 | 4.895 | 5.19 | 34.5 | 77 | 6 | 100 | 8 | 87 | 4 | 267 | 6 |
| Half step · 1917 | 2.448 | 4.895 | 5.19 | 34.4 | 32 | 45 | 102 | 7 | 86 | 4 | 267 | 6 |
| Permuted projection · 1917 | 2.448 | 4.895 | 5.19 | 34.6 | 1 | 76 | 91 | 21 | 89 | 1 | 264 | 9 |
| Low sensitivity · 1917 | 2.243 | 4.486 | 4.71 | 31.5 | 0 | 77 | 84 | 43 | 10 | 80 | 159 | 116 |
| Low sensitivity + refit · 1917 | 2.243 | 4.486 | 4.71 | 31.5 | 3 | 74 | 75 | 39 | 13 | 80 | 192 | 83 |

On the earlier [museum order checks](reports/operands.md), Switch requires both answers correct when the requested city changes. Name requires both correct after the city order reverses. Stable requires all sixteen variants of one family.

| Model | First / 128 | Second / 128 | Switch / 128 | Name / 128 | Stable / 16 |
|---|---:|---:|---:|---:|---:|
| 2.45B source · 1917 | 119 | 7 | 5 | 7 | 0 |
| Selected heads · 1917 | 115 | 121 | 110 | 112 | 12 |
| Arithmetic projection · 1917 | 116 | 58 | 55 | 57 | 0 |
| Half step · 1917 | 116 | 63 | 60 | 60 | 0 |
| Permuted projection · 1917 | 115 | 117 | 108 | 108 | 11 |
| Low sensitivity · 1917 | 105 | 106 | 84 | 95 | 2 |
| Low sensitivity + refit · 1917 | 126 | 48 | 48 | 48 | 0 |

## How much of the edit survives in a portable file?

We convert both the unedited source and arithmetic projection for seed 1917 to GGUF and check the prompt tokens in llama.cpp. The runtime is on the GB10 with 16 slots and 512 tokens per slot. A Mac measurement is still needed. We report the model file alone. Tools and their indexes would add to deployment size.

These sizes are measured on disk in decimal GB. The percentage compares the projected file with its native BF16 weights. Each format stores the same 2.448 billion parameters. Counts refer to finished behavior tests.

| Format | Source GB | Projection GB | Fraction of native | Tests finished |
|---|---:|---:|---:|---:|
| BF16 | 4.903 | 4.903 | 100.2% | 0 / 2 |
| Q4 K M | 1.552 | 1.552 | 31.7% | 0 / 2 |
| Q6 K | 2.016 | 2.016 | 41.2% | 0 / 2 |

The queued comparison includes BF16, Q4_K_M and Q6_K. No portable run has finished yet.

## From activation changes to weight edits

For each of 832 attention heads we measure how the log probability of the correct two digits would change if the output of that head were scaled slightly. We score both digits with the correct prefix. On twelve discovery families we prioritize subtraction when the target is second, penalizing a predicted loss on each of the other three tasks. We take 24 heads and move their output scales up or down by 25% in the predicted direction. Shifted uses other indices within the same layers. Opposite reverses the 24 directions.

We also rank groups of four heads sharing a key and value projection. We sum sensitivities within a group for each prompt before taking their root mean square. Low sensitivity turns off the two lowest groups in every layer. Random chooses two groups per layer using a fixed seed. The first seed fixes these choices across replications.

Predicted is the linear estimate for second-position subtraction on discovery data. The other columns measure actual changes in the correct answer’s log probability when we apply the entire intervention on 24 different families. Positive means more probability. The 95% intervals resample families 2,000 times and are exploratory.

| Activation change | Predicted | Read first | Read second | Subtract first | Subtract second (95%) |
|---|---:|---:|---:|---:|---:|
| Selected heads · 1917 | +6.06 | +0.01 | +0.09 | +0.38 | +1.79 (+1.46 to +2.14) |
| Shifted heads · 1917 | +0.80 | +0.00 | -0.04 | -0.32 | +0.68 (+0.52 to +0.83) |
| Opposite gain · 1917 | -6.06 | -0.26 | -0.66 | -5.47 | -7.23 (-7.93 to -6.48) |
| Low sensitivity · 1917 | +0.74 | -0.28 | -1.46 | -1.76 | -0.36 (-0.86 to +0.17) |
| Random · 1917 | -5.45 | -1.22 | -1.98 | -5.86 | -4.51 (-5.05 to -3.93) |

For the scale edits, we multiply the corresponding columns of the attention output weights. For the smaller models, we physically remove eight of 32 query heads and two of eight key and value heads from every block. The refit uses a regularized linear reconstruction of the original attention output from the retained heads. The energy control ranks groups by activation energy weighted by the squared output columns. Calibration uses separate text and discovery cases.

Every export must leave its source fingerprint unchanged after rollback. We verify the saved model independently and require it to reproduce the merged model’s scores before evaluating free answers. Rounding and changes in the shape of matrix multiplications can change the results relative to activation interventions.

| Reloaded edit | Read first | Read second | Subtract first | Subtract second (95%) |
|---|---:|---:|---:|---:|
| Selected heads · 1917 | +0.01 | +0.09 | +0.39 | +1.80 (+1.47 to +2.14) |
| Arithmetic projection · 1917 | +0.01 | +0.09 | +0.53 | +1.83 (+1.51 to +2.14) |
| Half step · 1917 | +0.01 | +0.07 | +0.36 | +1.47 (+1.20 to +1.73) |
| Permuted projection · 1917 | +0.01 | +0.09 | +0.47 | +1.85 (+1.52 to +2.19) |
| Low sensitivity · 1917 | -0.28 | -1.46 | -1.76 | -0.36 (-0.86 to +0.17) |
| Low sensitivity + refit · 1917 | -0.00 | -0.10 | -0.32 | -0.23 (-0.37 to -0.10) |

## Can we protect two-step subtraction?

After the first edit failed on hiking problems we measured the sensitivity of each of 256 inventory answers to the head gains. Arithmetic projection removes components of the proposed edit along these directions using a regularized least-squares solve. The comparison scrambles head identities within each layer before the same solve. We match the length of the vector of gain changes, which does not guarantee equal changes in the underlying weights. We also test half steps.

Cosine measures agreement with the original direction. Predicted RMS measures the root mean square change in log probability on the 256 calibration prompts. Lower is better for preserving their scores. The last two columns give actual mean changes during activation interventions on 64 separate inventory families. Each family varies the second sale and asks about stock after both sales or only the first. Zero means no average change and can hide individual losses. Check the reloaded models’ free answers above to see if this translates to successful reasoning.

| Direction | Length | Cosine | Predicted RMS | Both sales | First only |
|---|---:|---:|---:|---:|---:|
| Selected heads · 1917 | 1.225 | 1.000 | 0.684 | -0.699 | -0.000 |
| Half step · 1917 | 0.612 | 1.000 | 0.342 | -0.334 | -0.000 |
| Arithmetic projection · 1917 | 1.225 | 0.800 | 0.015 | -0.041 | -0.000 |
| Half projection · 1917 | 0.612 | 0.800 | 0.007 | -0.014 | -0.000 |
| Permuted projection · 1917 | 1.225 | 0.898 | 0.649 | -0.679 | -0.000 |
