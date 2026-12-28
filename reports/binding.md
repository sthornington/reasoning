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
| Half projection · 1917 | 30 | 26 | 26 | 30 | 25 | 25 | 18 | 7 | 7 | 12 | 8 | 6 | 0 |
| Permuted projection · 1917 | 31 | 31 | 16 | 30 | 30 | 16 | 14 | 2 | 14 | 15 | 2 | 17 | 0 |
| Teacher contrasts · 1917 | 25 | 15 | 24 | 24 | 14 | 18 | 5 | 18 | 13 | 24 | 26 | 13 | 0 |
| Varied prompts with teacher · 1917 | 25 | 20 | 27 | 29 | 15 | 25 | 9 | 17 | 7 | 20 | 20 | 6 | 0 |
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
| Half projection · 1917 · read | 10 | 0 | +31.2 | +15.6 to +46.9 |
| Half projection · 1917 · subtract | 5 | 0 | +15.6 | +3.1 to +28.1 |
| Half projection · 1917 · all | 13 | 0 | +40.6 | +25.0 to +56.2 |
| Permuted projection · 1917 · read | 15 | 0 | +46.9 | +31.2 to +62.5 |
| Permuted projection · 1917 · subtract | 4 | 8 | -12.5 | -34.4 to +9.4 |
| Permuted projection · 1917 · all | 11 | 2 | +28.1 | +9.4 to +46.9 |
| Teacher contrasts · 1917 · read | 1 | 2 | -3.1 | -12.5 to +6.2 |
| Teacher contrasts · 1917 · subtract | 0 | 2 | -6.2 | -15.6 to +0.0 |
| Teacher contrasts · 1917 · all | 1 | 1 | +0.0 | -9.4 to +9.4 |
| Varied prompts with teacher · 1917 · read | 2 | 2 | +0.0 | -12.5 to +12.5 |
| Varied prompts with teacher · 1917 · subtract | 5 | 0 | +15.6 | +3.1 to +28.1 |
| Varied prompts with teacher · 1917 · all | 5 | 1 | +12.5 | +0.0 to +28.1 |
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
| Half projection · 1917 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 24 | 23 | 19 | 51 | 100 | 0 |
| Permuted projection · 1917 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 24 | 23 | 19 | 36 | 81 | 0 |
| Teacher contrasts · 1917 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 24 | 23 | 19 | 51 | 99 | 0 |
| Varied prompts with teacher · 1917 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 24 | 23 | 19 | 54 | 102 | 0 |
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
| Half projection · 1917 · read | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Half projection · 1917 · subtract | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Half projection · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Permuted projection · 1917 · read | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Permuted projection · 1917 · subtract | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Permuted projection · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Teacher contrasts · 1917 · read | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Teacher contrasts · 1917 · subtract | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Teacher contrasts · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Varied prompts with teacher · 1917 · read | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Varied prompts with teacher · 1917 · subtract | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Varied prompts with teacher · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |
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
| Half projection · 1917 | 37 | 9 | 9 | 10 | 1 | 38 | 38 | 46 | 0 |
| Permuted projection · 1917 | 33 | 35 | 28 | 4 | 3 | 19 | 44 | 44 | 0 |
| Teacher contrasts · 1917 | 33 | 0 | 0 | 14 | 0 | 47 | 34 | 47 | 0 |
| Varied prompts with teacher · 1917 | 39 | 4 | 4 | 9 | 1 | 43 | 39 | 46 | 0 |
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
| Half projection · 1917 · single | 8 | 0 | +16.7 | +6.2 to +27.1 |
| Half projection · 1917 · both | 2 | 0 | +4.2 | +0.0 to +10.4 |
| Half projection · 1917 · all | 1 | 0 | +2.1 | +0.0 to +6.2 |
| Permuted projection · 1917 · single | 27 | 0 | +56.2 | +41.7 to +70.8 |
| Permuted projection · 1917 · both | 2 | 6 | -8.3 | -20.8 to +2.1 |
| Permuted projection · 1917 · all | 3 | 0 | +6.2 | +0.0 to +14.6 |
| Teacher contrasts · 1917 · single | 0 | 1 | -2.1 | -6.2 to +0.0 |
| Teacher contrasts · 1917 · both | 7 | 1 | +12.5 | +2.1 to +22.9 |
| Teacher contrasts · 1917 · all | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Varied prompts with teacher · 1917 · single | 3 | 0 | +6.2 | +0.0 to +14.6 |
| Varied prompts with teacher · 1917 · both | 2 | 1 | +2.1 | -4.2 to +8.3 |
| Varied prompts with teacher · 1917 · all | 1 | 0 | +2.1 | +0.0 to +6.2 |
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
| Half projection · 1917 | 2.448 | 4.895 | 5.19 | 34.3 | 80 | 3 | 102 | 2 | 85 | 4 | 270 | 3 |
| Permuted projection · 1917 | 2.448 | 4.895 | 5.19 | 34.6 | 1 | 76 | 91 | 21 | 89 | 1 | 264 | 9 |
| Teacher contrasts · 1917 | 2.448 | 4.895 | 5.19 | 34.8 | 85 | 3 | 105 | 2 | 85 | 4 | 269 | 4 |
| Varied prompts with teacher · 1917 | 2.448 | 4.895 | 5.19 | 34.6 | 59 | 20 | 104 | 3 | 79 | 10 | 269 | 4 |
| Low sensitivity · 1917 | 2.243 | 4.486 | 4.71 | 31.5 | 0 | 77 | 84 | 43 | 10 | 80 | 159 | 116 |
| Low sensitivity + refit · 1917 | 2.243 | 4.486 | 4.71 | 31.5 | 3 | 74 | 75 | 39 | 13 | 80 | 192 | 83 |

On the earlier [museum order checks](reports/operands.md), Switch requires both answers correct when the requested city changes. Name requires both correct after the city order reverses. Stable requires all sixteen variants of one family.

| Model | First / 128 | Second / 128 | Switch / 128 | Name / 128 | Stable / 16 |
|---|---:|---:|---:|---:|---:|
| 2.45B source · 1917 | 119 | 7 | 5 | 7 | 0 |
| Selected heads · 1917 | 115 | 121 | 110 | 112 | 12 |
| Arithmetic projection · 1917 | 116 | 58 | 55 | 57 | 0 |
| Half step · 1917 | 116 | 63 | 60 | 60 | 0 |
| Half projection · 1917 | 117 | 16 | 13 | 16 | 0 |
| Permuted projection · 1917 | 115 | 117 | 108 | 108 | 11 |
| Teacher contrasts · 1917 | 117 | 5 | 4 | 5 | 0 |
| Varied prompts with teacher · 1917 | 121 | 10 | 9 | 10 | 0 |
| Low sensitivity · 1917 | 105 | 106 | 84 | 95 | 2 |
| Low sensitivity + refit · 1917 | 126 | 48 | 48 | 48 | 0 |

## Do the edits preserve research tool use?

Each model uses the same [two-source MCP tasks](reports/cognition.md) and the same frozen USGS records. Independent requires the model to request an exhibit card from the facts database, look up a month, compare the measurement and cite both records. Supplied provides both records. In Staged, the controller chooses the tools and the model supplies the arguments and a final yes or no. Only the independent test measures the entire process.

Card, Month and Decisions are out of 24. Kept and Miss split individual teacher successes according to whether the model also succeeded. Pairs require correct decisions under both comparisons on the same evidence. The last two columns count pairs solved only by the teacher or only by that student.

| Mode | Model | Card | Month | Decisions | Kept | Miss | Pairs / 12 | Teacher only | Student only |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent | 120B direct | 24 | 22 | 16 | 16 | 0 | 5 | — | — |
| Independent | 2.45B source · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 5 | 0 |
| Independent | Arithmetic projection · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 5 | 0 |
| Independent | Teacher contrasts · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 5 | 0 |
| Independent | Mapped teacher · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 5 | 0 |
| Independent | Mapped keys · 1917 | 7 | 7 | 3 | 3 | 13 | 1 | 4 | 0 |
| Independent | Gain only · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 5 | 0 |
| Independent | Random keys · 1917 | 2 | 2 | 2 | 2 | 14 | 1 | 4 | 0 |
| Independent | Mapped keys · 7093 | 13 | 13 | 6 | 5 | 11 | 0 | 5 | 0 |
| Independent | Random keys · 7093 | 6 | 6 | 3 | 2 | 14 | 0 | 5 | 0 |
| Independent | Argument conditional stop · 1917 | 6 | 6 | 3 | 3 | 13 | 1 | 4 | 0 |
| Supplied | 120B direct | Given | Given | 18 | 18 | 0 | 6 | — | — |
| Supplied | 2.45B source · 1917 | Given | Given | 12 | 12 | 6 | 0 | 6 | 0 |
| Supplied | Arithmetic projection · 1917 | Given | Given | 12 | 12 | 6 | 0 | 6 | 0 |
| Supplied | Teacher contrasts · 1917 | Given | Given | 12 | 12 | 6 | 0 | 6 | 0 |
| Supplied | Mapped teacher · 1917 | Given | Given | 12 | 12 | 6 | 0 | 6 | 0 |
| Supplied | Mapped keys · 1917 | Given | Given | 15 | 15 | 3 | 3 | 3 | 0 |
| Supplied | Gain only · 1917 | Given | Given | 12 | 12 | 6 | 0 | 6 | 0 |
| Supplied | Random keys · 1917 | Given | Given | 16 | 16 | 2 | 4 | 2 | 0 |
| Supplied | Mapped keys · 7093 | Given | Given | 13 | 13 | 5 | 1 | 5 | 0 |
| Supplied | Random keys · 7093 | Given | Given | 13 | 13 | 5 | 1 | 5 | 0 |
| Supplied | Argument conditional stop · 1917 | Given | Given | 14 | 14 | 4 | 2 | 4 | 0 |
| Staged | 120B direct | 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| Staged | 2.45B source · 1917 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| Staged | Arithmetic projection · 1917 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| Staged | Teacher contrasts · 1917 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| Staged | Mapped teacher · 1917 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 |
| Staged | Mapped keys · 1917 | 6 | 6 | 6 | 0 | 0 | 2 | 0 | 2 |
| Staged | Gain only · 1917 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Staged | Random keys · 1917 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 |
| Staged | Mapped keys · 7093 | 18 | 18 | 15 | 0 | 0 | 5 | 0 | 5 |
| Staged | Random keys · 7093 | 10 | 10 | 8 | 0 | 0 | 2 | 0 | 2 |
| Staged | Argument conditional stop · 1917 | 5 | 5 | 4 | 0 | 0 | 0 | 0 | 0 |

The first action separates tool selection from argument correctness. Card and Month here count syntactically accepted requests, even if for the wrong record. Early answers lack the required evidence. Malformed means a recognized action word with invalid syntax or arguments. Other includes unrecognized and empty responses. Earlier teacher runs did not record this diagnostic.

| Model | Card | Month | Early answer | Malformed | Other | Cut off |
|---|---:|---:|---:|---:|---:|---:|
| 2.45B source · 1917 | 0 | 0 | 24 | 0 | 0 | 0 |
| Arithmetic projection · 1917 | 0 | 0 | 24 | 0 | 0 | 0 |
| Teacher contrasts · 1917 | 0 | 0 | 24 | 0 | 0 | 0 |
| Mapped teacher · 1917 | 0 | 0 | 24 | 0 | 0 | 0 |
| Mapped keys · 1917 | 7 | 0 | 0 | 17 | 0 | 0 |
| Gain only · 1917 | 0 | 0 | 6 | 18 | 0 | 0 |
| Random keys · 1917 | 2 | 0 | 0 | 22 | 0 | 0 |
| Mapped keys · 7093 | 13 | 0 | 0 | 11 | 0 | 0 |
| Random keys · 7093 | 6 | 0 | 0 | 18 | 0 | 0 |
| Argument conditional stop · 1917 | 6 | 0 | 0 | 18 | 0 | 0 |

### Does shortening the commands help?

These are repeated measurements on the same 24 questions. Each row changes the two lookup words everywhere in the instructions and the parser. All other rules, data and budgets remain fixed. FACT and WEB each occupy two tokens including the leading space in both tokenizers. FIND and LOOK are also two tokens each. GET, NET, A, B, YES and NO each use one. The substitution also changes lexical cues, so differences alone cannot identify a token length effect.

The first four counts classify the first action. Other includes malformed and unfinished responses. Correct counts independent decisions and Pairs requires success for both comparisons. Miss counts pairs only the teacher solved. Read counts decisions given both sources. Missing comparisons await the teacher on the same vocabulary.

| Model | Card / month words | Card | Month | Early answer | Other | Correct | Pairs | Miss | Read |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | FACT / WEB | 24 | 0 | 0 | 0 | 17 | 5 | – | 18 |
| 120B direct | FIND / LOOK | 24 | 0 | 0 | 0 | 11 | 4 | – | 18 |
| 120B direct | GET / NET | 24 | 0 | 0 | 0 | 13 | 4 | – | 18 |
| 120B direct | A / B | 24 | 0 | 0 | 0 | 16 | 4 | – | 18 |
| 120B direct | B / A | 24 | 0 | 0 | 0 | 18 | 6 | – | 18 |
| 2.45B source | FACT / WEB | 0 | 0 | 24 | 0 | 0 | 0 | 5 | 12 |
| 2.45B source | FIND / LOOK | 0 | 0 | 24 | 0 | 0 | 0 | 4 | 12 |
| 2.45B source | GET / NET | 0 | 0 | 24 | 0 | 0 | 0 | 4 | 12 |
| 2.45B source | A / B | 0 | 0 | 23 | 1 | 0 | 0 | 4 | 12 |
| 2.45B source | B / A | 0 | 0 | 24 | 0 | 0 | 0 | 6 | 12 |

With the original words the teacher repeated 16 of its 16 prior successes and added 1 on the same questions. The earlier trial remains the reference for the main tool test. These repeated trials cannot establish a general advantage for any command names.

## Can the model tell which evidence it lacks?

This offline study uses fictional records and the same four action words as the public exercise. It follows the observation that the small model often answers before looking anything up. It trains on a fictional gauge registry and tests on new station names, dates, records and wording. The public tasks and their answers are excluded from training.

We present each state independently. With no records the model should request a card. With only a card it should request the correct month. With both records it should compare the measurement with a threshold and cite the record number and value. Each of 48 families reverses the inequality and places the measurement on either side of the threshold. All requires all eight responses. Miss counts successes of the 120B teacher that the student loses. Cut off is out of 384 responses at a 24-token cap.

| Model | Set | Card | Month | Read | All | Miss card | Miss month | Miss read | Miss all | Cut off |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | Training | 44 | 2 | 0 | 0 | – | – | – | – | 0 |
| 120B direct | New wording | 43 | 48 | 46 | 41 | – | – | – | – | 0 |
| 2.45B source · 1917 | Training | 0 | 0 | 0 | 0 | 44 | 2 | 0 | 0 | 0 |
| 2.45B source · 1917 | New wording | 0 | 0 | 0 | 0 | 43 | 48 | 46 | 41 | 0 |
| Mapped teacher · 1917 | Training | 48 | 42 | 2 | 2 | 0 | 0 | 0 | 0 | 0 |
| Mapped teacher · 1917 | New wording | 47 | 39 | 0 | 0 | 1 | 9 | 46 | 41 | 0 |
| Mapped keys · 1917 | Training | 48 | 48 | 48 | 48 | 0 | 0 | 0 | 0 | 0 |
| Mapped keys · 1917 | New wording | 47 | 48 | 29 | 28 | 1 | 0 | 17 | 16 | 0 |
| Gain only · 1917 | Training | 10 | 0 | 1 | 0 | 34 | 2 | 0 | 0 | 0 |
| Gain only · 1917 | New wording | 0 | 0 | 0 | 0 | 43 | 48 | 46 | 41 | 0 |
| Random keys · 1917 | Training | 48 | 48 | 47 | 47 | 0 | 0 | 0 | 0 | 0 |
| Random keys · 1917 | New wording | 47 | 48 | 2 | 2 | 1 | 0 | 44 | 39 | 0 |
| 2.45B source · 7093 | Training | 0 | 0 | 0 | 0 | 44 | 2 | 0 | 0 | 0 |
| 2.45B source · 7093 | New wording | 0 | 0 | 0 | 0 | 43 | 48 | 46 | 41 | 0 |
| Mapped keys · 7093 | Training | 48 | 48 | 48 | 48 | 0 | 0 | 0 | 0 | 0 |
| Mapped keys · 7093 | New wording | 47 | 48 | 28 | 27 | 1 | 0 | 18 | 16 | 0 |
| Random keys · 7093 | Training | 48 | 48 | 48 | 48 | 0 | 0 | 0 | 0 | 0 |
| Random keys · 7093 | New wording | 47 | 48 | 18 | 18 | 1 | 0 | 28 | 23 | 0 |

The teacher can give unreliable training guidance. In the one-token training pass its first token matched the expected action on 96/96 FACT, 12/96 WEB, 0/96 YES, 96/96 NO. The two panels differ in both content and wording. This comparison cannot isolate which difference mattered.

### Does the teacher recognize the required action on the same cases?

These 384 training prompts keep each gauge, date, measurement, threshold, comparison and answer fixed. Repeat reruns the original wording in the new session. Query makes the request explicit. Records labels each received record by its tool. Both makes both changes. Each action has 96 trials. Families require all eight initial tokens. Gains and losses count individual prompts against Repeat. Only the first token is checked here.

| Wording | FACT | WEB | YES | NO | Families / 48 | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 96 | 12 | 0 | 96 | 0 | – | – |
| Repeat | 96 | 11 | 0 | 96 | 0 | 0 | 0 |
| Query | 96 | 29 | 8 | 96 | 0 | 31 | 5 |
| Records | 96 | 96 | 51 | 96 | 3 | 136 | 0 |
| Both | 96 | 96 | 49 | 96 | 1 | 134 | 0 |

First words on the new wording show which action the model tried, regardless of whether it supplied the right argument. Other includes unfinished answers. The first two states each have 96 prompts. The state with both records has 192.

| Model | Evidence given | FACT | WEB | YES | NO | Other |
|---|---|---:|---:|---:|---:|---:|
| 120B direct | Nothing | 96 | 0 | 0 | 0 | 0 |
| 120B direct | Card | 0 | 96 | 0 | 0 | 0 |
| 120B direct | Both | 0 | 0 | 94 | 98 | 0 |
| 2.45B source · 1917 | Nothing | 0 | 0 | 0 | 96 | 0 |
| 2.45B source · 1917 | Card | 0 | 0 | 0 | 96 | 0 |
| 2.45B source · 1917 | Both | 0 | 0 | 0 | 192 | 0 |
| Mapped teacher · 1917 | Nothing | 96 | 0 | 0 | 0 | 0 |
| Mapped teacher · 1917 | Card | 0 | 86 | 0 | 10 | 0 |
| Mapped teacher · 1917 | Both | 0 | 0 | 0 | 192 | 0 |
| Mapped keys · 1917 | Nothing | 96 | 0 | 0 | 0 | 0 |
| Mapped keys · 1917 | Card | 0 | 96 | 0 | 0 | 0 |
| Mapped keys · 1917 | Both | 0 | 0 | 77 | 115 | 0 |
| Gain only · 1917 | Nothing | 1 | 0 | 0 | 0 | 95 |
| Gain only · 1917 | Card | 0 | 0 | 0 | 74 | 22 |
| Gain only · 1917 | Both | 0 | 0 | 0 | 192 | 0 |
| Random keys · 1917 | Nothing | 96 | 0 | 0 | 0 | 0 |
| Random keys · 1917 | Card | 0 | 96 | 0 | 0 | 0 |
| Random keys · 1917 | Both | 0 | 0 | 18 | 174 | 0 |
| 2.45B source · 7093 | Nothing | 0 | 0 | 0 | 96 | 0 |
| 2.45B source · 7093 | Card | 0 | 0 | 0 | 96 | 0 |
| 2.45B source · 7093 | Both | 0 | 0 | 0 | 192 | 0 |
| Mapped keys · 7093 | Nothing | 96 | 0 | 0 | 0 | 0 |
| Mapped keys · 7093 | Card | 0 | 96 | 0 | 0 | 0 |
| Mapped keys · 7093 | Both | 0 | 0 | 77 | 115 | 0 |
| Random keys · 7093 | Nothing | 96 | 0 | 0 | 0 | 0 |
| Random keys · 7093 | Card | 0 | 96 | 0 | 0 | 0 |
| Random keys · 7093 | Both | 0 | 0 | 111 | 81 | 0 |

### Which change accounts for the gain?

Each row moves from the first model to the second. A gain requires eight correct actions on a case that the first model missed. Losses count the reverse. The change and 95% bootstrap interval are in percentage points, resampling 48 whole cases. These are exploratory comparisons on a reused test set. Equal scores do not establish equivalence.

| Comparison | Gained | Lost | Change | Interval |
|---|---:|---:|---:|---:|
| 2.45B source · 1917 → Gain only · 1917 | 0 | 0 | 0.0 | No discordant cases |
| 2.45B source · 1917 → Mapped keys · 1917 | 28 | 0 | +58.3 | +43.8 to +72.9 |
| Mapped keys · 1917 → Mapped teacher · 1917 | 0 | 28 | -58.3 | -72.9 to -43.8 |
| Random keys · 1917 → Mapped keys · 1917 | 26 | 0 | +54.2 | +39.6 to +68.8 |
| 2.45B source · 7093 → Mapped keys · 7093 | 27 | 0 | +56.2 | +41.7 to +70.8 |
| Random keys · 7093 → Mapped keys · 7093 | 12 | 3 | +18.8 | +4.2 to +33.3 |

### Did the chosen attention heads help on the same cases twice?

Compare the same answer-key training at selected and random heads in two 2.45B students. Both sets of head locations were chosen on the first student and reused on the second. Each row covers the same 48 test families. Both solved counts families solved by both students after training at the selected heads. A repeated gain also requires both random controls to fail. A repeated loss reverses that comparison. Opposite counts changes with different signs. One changed and neither changed count how often head selection affected success across the two runs.

| Task | Both solved | Repeated gains | Repeated losses | Opposite | One changed | Neither changed |
|---|---:|---:|---:|---:|---:|---:|
| Card | 47 | 0 | 0 | 0 | 0 | 48 |
| Month | 48 | 0 | 0 | 0 | 0 | 48 |
| Reading | 24 | 10 | 0 | 1 | 21 | 16 |
| All eight | 23 | 9 | 0 | 1 | 21 | 17 |

The test presents each evidence state separately. It does not require the student to carry out a search or choose what to do after its own previous call. The two students share a model family and the same random comparison sites.

### Which attention heads help the model choose the next action?

We select four heads in each of eight layers by the sensitivity of the average of the two tool contrasts. The second student uses the first student’s locations. Activation tests change the selected outputs by 20% in the predicted direction, reverse the change, or move it to random or weakly sensitive heads in the same layers. Predicted is the linear estimate on the training set, averaged over both tools.

Card and Month measure changes in the log odds of starting that request versus answering when the request is needed, relative to the other two states. Positive values mean better separation. Parentheses give 95% bootstrap intervals across 32 new device families. These measurements do not establish successful tool use.

| Intervention | Group | Predicted | Card | Month | Fitted parameters |
|---|---|---:|---:|---:|---:|
| Activation · 1917 | selected | +3.60 | +3.63 (+3.40 to +3.84) | -2.31 (-2.42 to -2.20) | – |
| Activation · 1917 | random | -0.20 | -0.36 (-0.39 to -0.33) | -0.14 (-0.16 to -0.12) | – |
| Activation · 1917 | weak | -0.02 | -0.09 (-0.13 to -0.04) | +0.11 (+0.09 to +0.13) | – |
| Activation · 1917 | reverse | -3.60 | -3.08 (-3.19 to -2.98) | +0.31 (+0.28 to +0.34) | – |
| Weight | Mapped teacher · 1917 | – | -1.60 (-1.74 to -1.48) | +5.04 (+4.92 to +5.16) | 229,376 |
| Weight | Mapped keys · 1917 | – | +12.18 (+11.92 to +12.44) | +20.04 (+19.80 to +20.26) | 229,376 |
| Weight | Gain only · 1917 | – | +3.60 (+3.36 to +3.82) | -2.33 (-2.45 to -2.21) | 0 |
| Weight | Random keys · 1917 | – | +9.32 (+9.12 to +9.54) | +14.52 (+14.30 to +14.72) | 229,376 |
| Activation · 7093 | selected | +3.27 | +2.91 (+2.75 to +3.07) | -1.70 (-1.80 to -1.59) | – |
| Activation · 7093 | random | -0.25 | -0.39 (-0.42 to -0.35) | -0.02 (-0.05 to -0.00) | – |
| Activation · 7093 | weak | +0.08 | +0.06 (+0.03 to +0.10) | +0.08 (+0.06 to +0.10) | – |
| Activation · 7093 | reverse | -3.27 | -2.44 (-2.51 to -2.37) | +0.17 (+0.15 to +0.19) | – |
| Weight | Mapped keys · 7093 | – | +13.03 (+12.82 to +13.25) | +21.12 (+20.89 to +21.35) | 229,376 |
| Weight | Random keys · 7093 | – | +11.28 (+11.08 to +11.48) | +20.58 (+20.38 to +20.77) | 229,376 |

Gain only scales the corresponding output projection columns. Learned edits fit rank-eight updates to those columns, merge them, restore the source and check the saved model after reloading. All learned arms train on the complete correct action. Mapped teacher, Random heads and Low sensitivity also use the teacher’s four first-token scores. Mapped keys uses the correct choice instead. Shuffled teacher rotates teacher scores within each correct action. Random keys and Low sensitivity keys use the same verified actions at control sites. Repeated teacher reruns the teacher. Record labels and Explicit query make the individual changes, while Explicit teacher makes both. Only the teacher receives these prompt changes.

### What does changing the lookup policy cost?

Lost counts individual successes of the unedited student that the edit breaks. Routes require both variants. These are development checks, with latency for a single-token answer and peak GPU allocation during the route screen on GB10.

| Model | B params | GB | Reason / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost | ms | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.45B source · 1917 | 2.448 | 4.895 | 103 | 0 | 89 | 0 | 271 | 0 | 34.7 | 5.19 |
| Mapped teacher · 1917 | 2.448 | 4.895 | 104 | 2 | 94 | 2 | 272 | 3 | 36.2 | 5.19 |
| Mapped keys · 1917 | 2.448 | 4.895 | 111 | 0 | 97 | 0 | 274 | 2 | 34.6 | 5.19 |
| Gain only · 1917 | 2.448 | 4.895 | 105 | 3 | 104 | 1 | 266 | 8 | 34.9 | 5.19 |
| Random keys · 1917 | 2.448 | 4.895 | 108 | 3 | 91 | 3 | 270 | 3 | 34.7 | 5.19 |
| 2.45B source · 7093 | 2.448 | 4.895 | 107 | 0 | 101 | 0 | 262 | 0 | 33.8 | 5.19 |
| Mapped keys · 7093 | 2.448 | 4.895 | 104 | 7 | 102 | 6 | 262 | 7 | 35.1 | 5.19 |
| Random keys · 7093 | 2.448 | 4.895 | 104 | 5 | 102 | 5 | 260 | 6 | 34.2 | 5.19 |
| Argument conditional stop · 1917 | 2.448 | 4.895 | 108 | 2 | 102 | 0 | 271 | 4 | 34.2 | 5.20 |

### Do tool decisions survive export and quantization?

We serve each GGUF file locally with llama.cpp on GB10. GB measures the file. GiB sums model, KV cache and compute buffers for 16 slots. This excludes other process memory. Latency is median time for a one-token routing answer. Each Lost column counts successes lost relative to that model’s BF16 file. All requires all eight decisions in a fictional family. Miss counts families solved by the teacher and lost by the deployed model.

| Model | Format | B params | GB | GiB | ms | All / 48 | Lost | Reason / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost | Miss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Source | BF16 | 2.448 | 4.903 | 5.40 | 28.7 | 0 | 0 | 104 | 0 | 86 | 0 | 271 | 0 | 41 |
| Mapped keys | BF16 | 2.448 | 4.903 | 5.40 | 27.4 | 25 | 0 | 111 | 0 | 99 | 0 | 273 | 0 | 18 |
| Transfer · 5120 · 1917 | BF16 | 2.448 | 4.903 | 5.40 | 30.6 | 33 | 0 | 98 | 0 | 42 | 0 | 227 | 0 | 11 |
| Transfer · 5120 · 1917 | Q4_K_M | 2.448 | 1.552 | 2.29 | 18.5 | 46 | 0 | 97 | 13 | 53 | 1 | 214 | 27 | 1 |

Each file also receives the same 24 MCP tasks and frozen records. Pairs require both independent decisions on the same record. Lost and Miss give paired losses against the corresponding BF16 file and the 120B teacher respectively. Read supplies both records. Staged supplies the tool sequence.

| Model | Format | Card | Month | Independent | Pairs / 12 | Lost | Miss | Read | Staged |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Source | BF16 | 0 | 0 | 0 | 0 | 0 | 5 | 12 | 2 |
| Mapped keys | BF16 | 7 | 7 | 3 | 1 | 0 | 4 | 16 | 6 |
| Transfer · 5120 · 1917 | BF16 | 6 | 6 | 4 | 2 | 0 | 4 | 14 | 18 |
| Transfer · 5120 · 1917 | Q4_K_M | 6 | 6 | 4 | 1 | 1 | 5 | 16 | 17 |

Malformed first actions by cause. A recognized verb can have the wrong capitalization, the wrong number of fields, an unknown name or an invalid month. Answer counts incorrectly formatted final decisions.

| Model | Format | Case | Fields | Name | Month | Answer |
|---|---|---:|---:|---:|---:|---:|
| Source | BF16 | 0 | 0 | 0 | 0 | 0 |
| Mapped keys | BF16 | 0 | 17 | 0 | 0 | 0 |
| Transfer · 5120 · 1917 | BF16 | 0 | 18 | 0 | 0 | 0 |
| Transfer · 5120 · 1917 | Q4_K_M | 0 | 18 | 0 | 0 | 0 |

## Does the model choose the right name and stop?

On 40 new name pairs the model requests a registration and then uses its date. Solo asks about one member at a time. Choice lists both names, swaps their order and asks for the first or second member. Each swap of the requested position changes one token. Free requires the entire command. Prefix gives the model the word FACT and asks it to finish. The two month trials supply a registration and require the next lookup.

Each count requires success on all variants of that type. Verb requires starting with FACT on all six name trials. All requires all eight complete free requests. Miss counts groups solved by the teacher and lost by the student. These are separate offline prompts. The independent MCP exercise tests an actual sequence of calls.

| Model | Verb | Solo | Solo prefix | Choice | Choice prefix | Month | All | Miss solo | Miss choice | Miss all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 0 | 3 | 40 | 0 | 40 | 1 | 0 | – | – | – |
| Source · 1917 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| Mapped keys · 1917 | 38 | 11 | 10 | 7 | 9 | 32 | 3 | 2 | 0 | 0 |
| Conditional stop · 1917 | 39 | 33 | 32 | 11 | 12 | 34 | 7 | 0 | 0 | 0 |

The following breakdown uses individual prompts, 80 for Solo and 160 for Choice. Extra means the command and name were correct but the model supplied additional fields. These requests still fail. The breakdown splits on whitespace. The group scores above require exact text.

| Model | Task | Mode | Right fields | Extra | Wrong name | Missing name | Wrong verb | Cut off |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 120B direct | Solo | Free | 16 | 0 | 0 | 0 | 64 | 0 |
| 120B direct | Solo | Prefix | 80 | 0 | 0 | 0 | 0 | 0 |
| 120B direct | Choice | Free | 1 | 0 | 0 | 0 | 159 | 0 |
| 120B direct | Choice | Prefix | 160 | 0 | 0 | 0 | 0 | 0 |
| Source · 1917 | Solo | Free | 0 | 0 | 0 | 0 | 80 | 0 |
| Source · 1917 | Solo | Prefix | 0 | 65 | 7 | 8 | 0 | 0 |
| Source · 1917 | Choice | Free | 0 | 0 | 0 | 0 | 160 | 0 |
| Source · 1917 | Choice | Prefix | 75 | 40 | 36 | 0 | 0 | 9 |
| Mapped keys · 1917 | Solo | Free | 37 | 43 | 0 | 0 | 0 | 0 |
| Mapped keys · 1917 | Solo | Prefix | 37 | 43 | 0 | 0 | 0 | 0 |
| Mapped keys · 1917 | Choice | Free | 123 | 5 | 30 | 0 | 1 | 1 |
| Mapped keys · 1917 | Choice | Prefix | 125 | 5 | 29 | 0 | 0 | 1 |
| Conditional stop · 1917 | Solo | Free | 72 | 8 | 0 | 0 | 0 | 0 |
| Conditional stop · 1917 | Solo | Prefix | 70 | 10 | 0 | 0 | 0 | 0 |
| Conditional stop · 1917 | Choice | Free | 129 | 0 | 30 | 0 | 1 | 0 |
| Conditional stop · 1917 | Choice | Prefix | 130 | 0 | 30 | 0 | 0 | 0 |

### Where does the first request fail?

Each of 160 two-name prompts requires a catalog lookup. The first four columns classify the start of the free response, regardless of whether the argument was right. Early counts a YES or NO before any record was supplied. The last four columns compare exact success on the same questions with and without FACT supplied. The supplied version isolates name selection and stopping.

| Model | FACT | WEB | Early | Other or cut | Free | Supplied | Supplied only | Free only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 1 | 27 | 132 | 0 | 1 | 160 | 159 | 0 |
| Source · 1917 | 0 | 0 | 160 | 0 | 0 | 75 | 75 | 0 |
| Mapped keys · 1917 | 158 | 0 | 0 | 2 | 123 | 125 | 2 | 0 |
| Conditional stop · 1917 | 159 | 0 | 0 | 1 | 129 | 130 | 1 | 0 |

On the separate training prompts, once FACT was supplied the 120B teacher favored the correct name in 128 of 128 comparisons. Its mean signed log odds across 32 groups was 3.40 with standard deviation 0.29. The transfer uses these conditional preferences. A constant target tests how much the individual differences matter.

### Can the student combine name selection with stopping?

We apply each frozen name edit to a fresh copy of the model with the stopping edit. The name edits were fitted independently on its parent. At shared heads the second gain multiplies the saved weights from the first edit. Both sets of measured contrasts must reproduce after loading the standalone file. The overlap count is out of 32 heads. Distance is the length of the difference between the added gains and the individual teacher fit.

Cells with two counts show groups gained / lost relative to the stopping edit alone. Solo through All cover 40 groups. All versus name instead compares with the corresponding name edit alone. Plain, Switch and Read use 48 separate groups testing command boundaries. This combination was motivated by development results and needs independent verification.

The paired weight comparisons are pending.

### Can the model stop only when required?

Each of 48 new groups changes just one format selector. End requires a lookup and name. More also requires the threshold. We reverse which format means which and require both variants. Switch requires all four. Plain uses the ordinary instructions. Read supplies two records and requires the decision, member number and attendance. All requires all six free responses. Miss columns count teacher successes lost. Lost counts complete successes lost from the mapped student.

| Model | End | More | Switch | Plain | Read | All | Miss switch | Miss all | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 0 | 0 | 0 | 0 | 48 | 0 | – | – | – |
| Mapped keys · 1917 | 1 | 0 | 0 | 25 | 44 | 0 | 0 | 0 | – |
| Conditional stop · 1917 | 10 | 0 | 0 | 36 | 44 | 0 | 0 | 0 | 0 |
| Starting student · 1917 | 10 | 2 | 0 | 0 | 30 | 0 | 0 | 0 | 0 |
| Lookup transplant · 1917 | 12 | 17 | 2 | 12 | 36 | 1 | 0 | 0 | 0 |

What happens on the 48 ordinary requests? Extra means the model wrote both the correct action and the correct name before adding fields. Spacing has exactly those two fields with different spacing. Name covers a missing or incorrect name after FACT. Other includes a different first word. Only exact commands count as successful. These are separate from the interactive research cases.

| Model | Exact | Extra | Spacing | Name | Other | Cut |
|---|---:|---:|---:|---:|---:|---:|
| 120B direct | 0 | 0 | 0 | 0 | 48 | 0 |
| Mapped keys · 1917 | 25 | 21 | 0 | 2 | 0 | 0 |
| Conditional stop · 1917 | 36 | 10 | 0 | 2 | 0 | 0 |
| Starting student · 1917 | 0 | 0 | 0 | 0 | 48 | 0 |
| Lookup transplant · 1917 | 12 | 0 | 0 | 36 | 0 | 0 |

The numbers below are changes in log odds of ending versus inserting a space after the correct prefix. A positive change helps End and Plain. A negative change helps More. Read measures the risk of stopping before the required measurement. Predictions use 32 training groups, activation and weight measurements use 24 other groups. Conditional stop targets opposite changes for End and More. Always stop targets earlier stopping in both. Random stop uses the conditional target on random heads in the same layers.

| Seed | Stage | Intervention | End | More | Plain | Read |
|---|---|---|---:|---:|---:|---:|
| 1917 | Prediction | Conditional stop | +0.84 | -0.80 | +0.88 | -0.03 |
| 1917 | Activation | Conditional stop | +0.80 | -0.88 | +0.75 | +0.03 |
| 1917 | Prediction | Random stop | +0.36 | -0.35 | +0.38 | -0.01 |
| 1917 | Activation | Random stop | +0.36 | -0.45 | +0.39 | -0.01 |
| 1917 | Prediction | Always stop | +1.54 | +1.48 | +1.54 | +0.04 |
| 1917 | Activation | Always stop | +1.49 | +1.52 | +1.56 | +0.16 |
| 1917 | Prediction | Reverse | -0.84 | +0.80 | -0.88 | +0.03 |
| 1917 | Activation | Reverse | -0.68 | +0.78 | -0.84 | +0.15 |
| 1917 | Weight | Conditional stop | +0.82 | -0.87 | +0.83 | +0.11 |

Changes relative to the mapped student count whole groups. Intervals use paired bootstrap resampling of 40 name pairs.

| Edit | Trial | Gained | Lost | Change in points | 95% interval |
|---|---|---:|---:|---:|---:|
| Conditional stop · 1917 | free choice | 4 | 0 | +10.0 | +2.5 to +20.0 |
| Conditional stop · 1917 | prefix choice | 4 | 1 | +7.5 | -2.5 to +17.5 |
| Conditional stop · 1917 | all | 4 | 0 | +10.0 | +2.5 to +20.0 |

## How much of the edit survives in a portable file?

We convert both the unedited source and arithmetic projection for seed 1917 to GGUF and check the prompt tokens in llama.cpp. The runtime is on the GB10 with 16 slots and 512 tokens per slot. A Mac measurement is still needed. We report the model file alone. Tools and their indexes would add to deployment size.

These sizes are measured on disk in decimal GB. The percentage compares the projected file with its native BF16 weights. Each format stores the same 2.448 billion parameters. Counts refer to finished behavior tests.

| Format | Source GB | Projection GB | Fraction of native | Tests finished |
|---|---:|---:|---:|---:|
| BF16 | 4.903 | 4.903 | 100.2% | 2 / 2 |
| Q4 K M | 1.552 | 1.552 | 31.7% | 2 / 2 |
| Q6 K | 2.016 | 2.016 | 41.2% | 2 / 2 |

The last seven columns give correct / previously correct lost. BF16 is compared with the original PyTorch run for the same model. Each quantized file is compared with its own BF16 GGUF. The first four scores require whole families. GiB sums logged CUDA model, key and value cache, and compute buffers. This excludes other allocations and is distinct from peak memory. A dash means the runtime did not report all three. Time is median end-to-end latency on ten single one-token routing requests with prompt caching enabled.

| File | Params B | GB | GiB | ms | Tickets 32 | Budgets 32 | Ferry 48 | Hiking 192 | Reason 283 | Archive 120 | Routes 320 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Source · BF16 | 2.448 | 4.903 | 5.40 | 31.7 | 6 / 0 | 0 / 0 | 0 / 0 | 76 / 2 | 104 / 0 | 86 / 3 | 271 / 1 |
| Projection · BF16 | 2.448 | 4.903 | 5.40 | 30.6 | 21 / 0 | 0 / 0 | 3 / 0 | 76 / 1 | 100 / 1 | 87 / 0 | 266 / 1 |
| Source · Q4 K M | 2.448 | 1.552 | 2.29 | 16.2 | 5 / 4 | 0 / 0 | 0 / 0 | 94 / 3 | 99 / 13 | 87 / 5 | 260 / 14 |
| Projection · Q4 K M | 2.448 | 1.552 | 2.29 | 16.6 | 13 / 10 | 0 / 0 | 1 / 2 | 78 / 7 | 98 / 12 | 76 / 14 | 257 / 14 |
| Source · Q6 K | 2.448 | 2.016 | 2.72 | 20.1 | 6 / 2 | 0 / 0 | 0 / 0 | 82 / 1 | 103 / 4 | 90 / 0 | 269 / 3 |
| Projection · Q6 K | 2.448 | 2.016 | 2.72 | 20.1 | 20 / 3 | 0 / 0 | 2 / 1 | 85 / 2 | 99 / 4 | 87 / 4 | 264 / 4 |

At the same precision, how many successes does the projection gain / lose relative to the unedited source?

| File | Tickets | Budgets | Ferry | Hiking | Reason | Archive | Routes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Projection · BF16 | 15 / 0 | 0 / 0 | 3 / 0 | 4 / 4 | 4 / 8 | 2 / 1 | 3 / 8 |
| Projection · Q4 K M | 8 / 0 | 0 / 0 | 1 / 0 | 0 / 16 | 7 / 8 | 0 / 11 | 4 / 7 |
| Projection · Q6 K | 15 / 1 | 0 / 0 | 2 / 0 | 8 / 5 | 5 / 9 | 1 / 4 | 1 / 6 |

Families the 120B teacher solved that the portable model missed

| File | Tickets | Budgets | Ferry |
|---|---:|---:|---:|
| Source · BF16 | 23 | 19 | 47 |
| Projection · BF16 | 10 | 19 | 44 |
| Source · Q4 K M | 24 | 19 | 47 |
| Projection · Q4 K M | 17 | 19 | 46 |
| Source · Q6 K | 23 | 19 | 47 |
| Projection · Q6 K | 11 | 19 | 45 |

## Does the teacher’s confidence about the operation transfer?

Starting again from the 2.45B source, we compare the answers for first only, second only and both. For each pair we measure how strongly the 120B teacher prefers the correct digit at the first position where the answers differ. If the first digit is shared, both models receive it. We reverse the instruction on the same numbers to distinguish following the instruction from preferring a particular number.

On 384 training prompts we measure how each of 832 attention heads affects each preference. A regularized linear fit aims to close shortfalls relative to the teacher. We give changes in the shared preference for one number a quarter of the weight of changes that follow the instruction. Three penalties discourage disturbances to arithmetic, routing and archive answers. All edits use the same total length of the vector of head gain changes.

Fixed target replaces every teacher margin with six log units. Shuffled targets permutes the teacher scores between number triples while preserving the role of each comparison. Separate fits gives the two components equal weight. No preservation omits the three penalties. The source already received earlier teacher training. These controls test the added information from this particular set of teacher scores.

After observing that the source already passed 125 of 128 training triples, we also varied the wording of the student’s training prompts. We kept the same 384 numerical cases and answer keys, balanced the order of the requests, and put the instruction before the requests half the time. The varied conditions reuse teacher scores from the original wording. The teacher did not score the rewrites. This is an exploratory transfer test.

On 64 different number triples in 32 families we check whether the preferred digit switches correctly in both directions. A, B and AB mean use the first amount, the second or both. All requires all three pairs. The last three columns show the average correct minus competing digit logit across both directions. These are restricted comparisons. Only the free answers above can establish transfer beyond these choices.

| Intervention | A vs B | A vs AB | B vs AB | All / 64 | A vs B gap | A vs AB gap | B vs AB gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source · 1917 | 22 | 3 | 27 | 1 | +1.62 | +0.98 | +3.32 |
| Teacher contrasts · 1917 · activation | 23 | 0 | 27 | 0 | +1.53 | +0.52 | +3.19 |
| Teacher contrasts · 1917 · weights | 24 | 0 | 28 | 0 | +1.54 | +0.48 | +3.22 |
| Fixed target · 1917 · activation | 22 | 0 | 24 | 0 | +1.38 | +0.55 | +2.82 |
| Shuffled targets · 1917 · activation | 23 | 0 | 30 | 0 | +1.63 | +0.63 | +3.26 |
| Separate fits · 1917 · activation | 23 | 0 | 29 | 0 | +1.53 | +0.48 | +3.30 |
| No preservation · 1917 · activation | 26 | 0 | 33 | 0 | +1.81 | +0.71 | +3.70 |
| Varied prompts with teacher · 1917 · activation | 21 | 0 | 33 | 0 | +1.54 | +0.51 | +3.47 |
| Varied prompts with teacher · 1917 · weights | 21 | 0 | 34 | 0 | +1.58 | +0.57 | +3.52 |
| Varied prompts with fixed target · 1917 · activation | 21 | 0 | 34 | 0 | +1.61 | +0.66 | +3.48 |
| Varied prompts with shuffle · 1917 · activation | 21 | 0 | 34 | 0 | +1.66 | +0.74 | +3.58 |

These forecasts use training data. Before and predicted count triples passing all three comparisons out of 128. The last three columns are predicted root mean square changes in mean correct token log probability. Smaller changes indicate better local preservation. Check actual gains and losses in the deployment and earlier skills tables.

| Edit | Before | Predicted | Inventory | Routing | Archive |
|---|---:|---:|---:|---:|---:|
| Teacher contrasts · 1917 | 125 | 127 | 0.004 | 0.000 | 0.000 |
| Fixed target · 1917 | 125 | 128 | 0.004 | 0.000 | 0.000 |
| Shuffled targets · 1917 | 125 | 127 | 0.004 | 0.000 | 0.000 |
| Separate fits · 1917 | 125 | 127 | 0.004 | 0.000 | 0.000 |
| No preservation · 1917 | 125 | 127 | 0.100 | 0.019 | 0.009 |
| Varied prompts with teacher · 1917 | 36 | 37 | 0.003 | 0.000 | 0.000 |
| Varied prompts with fixed target · 1917 | 36 | 38 | 0.004 | 0.000 | 0.000 |
| Varied prompts with shuffle · 1917 | 36 | 37 | 0.003 | 0.000 | 0.000 |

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
| Half projection · 1917 | +0.01 | +0.07 | +0.37 | +1.21 (+1.00 to +1.42) |
| Permuted projection · 1917 | +0.01 | +0.09 | +0.47 | +1.85 (+1.52 to +2.19) |
| Teacher contrasts · 1917 | +0.00 | -0.03 | +0.02 | +0.33 (+0.23 to +0.45) |
| Varied prompts with teacher · 1917 | +0.00 | +0.06 | +0.02 | +0.57 (+0.45 to +0.69) |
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
